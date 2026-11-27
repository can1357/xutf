//! Incremental UTF-16 and UTF-32 to UTF-8 encoding with error handling: the
//! counterpart of [`decode`](crate::decode) for text that is not UTF-8 yet.
//!
//! [`Utf8Encoder`] encodes code units cut anywhere into a caller's buffer and
//! returns the `&str` it wrote: strictly, stopping at a unit that encodes no
//! character ([`EncodeError`]: a lone UTF-16 surrogate, a UTF-32 surrogate or
//! value past U+10FFFF), or lossily, one U+FFFD each, as
//! [`String::from_utf16_lossy`] does. A high surrogate an input ends with
//! waits for the next input to pair it. [`LossyEncoder`] pushes the text to a
//! callback, as [`LossyDecoder`](crate::LossyDecoder) does for bytes.
//!
//! ```
//! let units: Vec<u16> = "a🦀b".encode_utf16().collect();
//! let mut text = String::new();
//! let mut encoder = xutf::LossyEncoder::<xutf::Utf16, _>::new(|piece| text.push_str(piece));
//! encoder.feed(&units[..2]); // cuts the crab's surrogate pair
//! encoder.feed(&units[2..]);
//! encoder.feed(&[0xdc00]); // a lone low surrogate
//! drop(encoder);
//! assert_eq!(text, "a🦀b\u{fffd}");
//! ```
//!
//! Both source encodings use validating variants of the SIMD transcoding
//! kernels. Foreign-endian input is swapped a block at a time first.

use core::{fmt, mem::MaybeUninit, slice, str};
use std::error::Error;

use crate::{
	REPLACEMENT_CHARACTER,
	convert::{AsciiCase, transcode_into},
	encoding::Encoding,
	unit::Unit,
	utf8::Utf8,
	utf16::Utf16,
	utf32::Utf32,
};

/// Units checked and encoded per step: a block and its UTF-8 stay in L1.
const BLOCK: usize = 4096;

/// Encodes as many Rust `char`s as fit in `out`, returning their UTF-8 and
/// advancing `input` past them. The next character stays unread if it does
/// not fit. Bytes beyond the returned text may have been used as scratch.
///
/// ```
/// let mut input = &['a', '🦀', '中'][..];
/// assert_eq!(xutf::encode_chars(&mut input, &mut [0; 5]), "a🦀");
/// assert_eq!(input, ['中']);
/// ```
pub fn encode_chars<'o>(input: &mut &[char], out: &'o mut [u8]) -> &'o str {
	// SAFETY: `char` has the size, alignment and bit representation of `u32`,
	// restricted to scalar values. Both slices are shared.
	let units = unsafe { slice::from_raw_parts(input.as_ptr().cast::<u32>(), input.len()) };
	let (read, written) = transcode_into::<Utf32, Utf8>(units, out, AsciiCase::Preserve);
	*input = &input[read..];
	// SAFETY: every input was a `char`, so its UTF-8 is well-formed.
	unsafe { str::from_utf8_unchecked(&out[..written]) }
}

/// A source encoding for [`Utf8Encoder`]: UTF-16 or UTF-32, either byte
/// order. UTF-8 needs no encoding; [`decode`](crate::decode) validates it.
pub trait StreamEncode: Encoding {
	/// Encodes the start of `units` (native order) into `out`, up to a unit
	/// that encodes no character, a high surrogate last, or a full `out`:
	/// the units read and bytes written.
	#[doc(hidden)]
	fn encode_prefix(units: &[Self::Unit], out: &mut [u8]) -> (usize, usize);

	/// Why [`StreamEncode::encode_prefix`] stopped before `units` (native
	/// order, not empty).
	#[doc(hidden)]
	fn stop(units: &[Self::Unit]) -> Stop;

	/// Encodes a run starting with a known invalid unit into `out`.
	#[doc(hidden)]
	fn replace_prefix(_units: &[Self::Unit], out: &mut [u8]) -> (usize, usize) {
		replace_unit(out)
	}
}

/// Why [`StreamEncode::encode_prefix`] stopped before the end of its units.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stop {
	/// The next character does not fit.
	Full,
	/// The next unit encodes no character.
	Invalid,
	/// A high surrogate ends the units: the next input may pair it.
	Cut,
}

impl<const FOREIGN: bool> StreamEncode for Utf16<FOREIGN> {
	#[inline(always)]
	fn encode_prefix(units: &[u16], out: &mut [u8]) -> (usize, usize) {
		crate::native::transcode::<Utf16, Utf8, true>(units, out)
			.expect("native UTF-16 to UTF-8 has a kernel")
	}

	fn replace_prefix(units: &[u16], out: &mut [u8]) -> (usize, usize) {
		crate::native::repair_utf16(units, out).unwrap_or_else(|| replace_unit(out))
	}

	fn stop(units: &[u16]) -> Stop {
		match units[0] & 0xfc00 {
			0xd800 => match units.get(1) {
				None => Stop::Cut,
				Some(&low) if low & 0xfc00 == 0xdc00 => Stop::Full,
				Some(_) => Stop::Invalid,
			},
			0xdc00 => Stop::Invalid,
			_ => Stop::Full,
		}
	}
}

impl<const FOREIGN: bool> StreamEncode for Utf32<FOREIGN> {
	fn encode_prefix(units: &[u32], out: &mut [u8]) -> (usize, usize) {
		crate::native::transcode::<Utf32, Utf8, true>(units, out)
			.expect("native UTF-32 to UTF-8 has a kernel")
	}

	fn stop(units: &[u32]) -> Stop {
		if char::from_u32(units[0]).is_some() {
			Stop::Full
		} else {
			Stop::Invalid
		}
	}
}

/// A code unit that encodes no character: a UTF-16 surrogate without its
/// other half, or a UTF-32 surrogate or value past U+10FFFF. One U+FFFD in
/// lossy encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncodeError {
	unit: u32,
}

impl EncodeError {
	/// The unit, in native byte order.
	#[must_use]
	pub const fn unit(&self) -> u32 {
		self.unit
	}
}

impl fmt::Display for EncodeError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self.unit {
			0xd800..=0xdfff => write!(f, "unpaired surrogate {:#06x}", self.unit),
			unit => write!(f, "{unit:#x} is past U+10FFFF"),
		}
	}
}

impl Error for EncodeError {}

/// Encodes UTF-16 or UTF-32 cut anywhere into UTF-8, holding a surrogate
/// pair cut between two inputs.
///
/// ```
/// use xutf::{Utf8Encoder, Utf16};
///
/// let units: Vec<u16> = "中🦀".encode_utf16().collect();
/// let (mut out, mut encoder) = ([0; 16], Utf8Encoder::<Utf16>::new());
/// let mut input = &units[..2]; // the crab's high surrogate last
/// assert_eq!(encoder.encode(&mut input, &mut out), Ok("中"));
/// assert!(input.is_empty() && encoder.is_pending());
/// let mut input = &[units[2], 0xd800, 0x41][..];
/// assert_eq!(encoder.encode(&mut input, &mut out), Ok("🦀"));
/// assert_eq!(encoder.encode(&mut input, &mut out).unwrap_err().unit(), 0xd800);
/// assert_eq!(encoder.encode_lossy(&mut input, &mut out), "A");
/// assert_eq!(encoder.finish(), Ok(()));
/// ```
pub struct Utf8Encoder<E: StreamEncode> {
	/// A high surrogate the last input ended with, native order.
	high: Option<E::Unit>,
}

impl<E: StreamEncode> Utf8Encoder<E> {
	/// An encoder between characters.
	#[must_use]
	pub const fn new() -> Self {
		Self { high: None }
	}

	/// Whether a high surrogate waits for its pair.
	#[must_use]
	pub const fn is_pending(&self) -> bool {
		self.high.is_some()
	}

	/// Encodes the start of `input` into `out`, advancing `input` past what
	/// it read, and returns the text written at the start of `out`.
	///
	/// Stops at the end of `input`, when `out` is full, or before a unit that
	/// encodes no character, which the next call reports. A high surrogate
	/// `input` ends with is read and waits for the next call. An `out`
	/// shorter than four bytes may not fit the next character.
	/// The SIMD kernel may use bytes after the returned text as scratch.
	///
	/// # Errors
	///
	/// [`EncodeError`] for the ill-formed unit `input` started with (read),
	/// or for a waiting high surrogate `input` does not pair (not read).
	pub fn encode<'o>(
		&mut self,
		input: &mut &[E::Unit],
		out: &'o mut [u8],
	) -> Result<&'o str, EncodeError> {
		let written = self.run::<false>(input, out)?;
		Ok(text(out, written))
	}

	/// [`Utf8Encoder::encode`], writing U+FFFD for each ill-formed unit.
	pub fn encode_lossy<'o>(&mut self, input: &mut &[E::Unit], out: &'o mut [u8]) -> &'o str {
		let written = self
			.run::<true>(input, out)
			.expect("lossy mode replaces every invalid unit");
		text(out, written)
	}

	/// Ends the input.
	///
	/// # Errors
	///
	/// [`EncodeError`] for a high surrogate the last input ended with: one
	/// U+FFFD in lossy encoding.
	pub fn finish(&mut self) -> Result<(), EncodeError> {
		self
			.high
			.take()
			.map_or(Ok(()), |high| Err(EncodeError { unit: high.to_u32() }))
	}

	/// [`Utf8Encoder::encode`], or with `LOSSY` [`Utf8Encoder::encode_lossy`]:
	/// the bytes written to `out`, all well-formed UTF-8.
	fn run<const LOSSY: bool>(
		&mut self,
		input: &mut &[E::Unit],
		out: &mut [u8],
	) -> Result<usize, EncodeError> {
		let mut rest = *input;
		let mut o = 0;
		if let Some(high) = self.high {
			let Some(&next) = rest.first() else {
				return Ok(0);
			};
			let low = native::<E>(next).to_u32();
			if low & 0xfc00 == 0xdc00 {
				let Some(dst) = out.first_chunk_mut::<4>() else {
					return Ok(0);
				};
				pair(high.to_u32(), low).encode_utf8(dst);
				(o, rest) = (4, &rest[1..]);
			} else if !LOSSY {
				self.high = None;
				return Err(EncodeError { unit: high.to_u32() });
			} else if let Some(dst) = out.first_chunk_mut::<3>() {
				dst.copy_from_slice(REPLACEMENT_CHARACTER.as_bytes());
				o = 3;
			} else {
				return Ok(0);
			}
			self.high = None;
		}
		let mut swapped = MaybeUninit::<[E::Unit; BLOCK]>::uninit();
		// The start of `rest` in native order, and whether it is all of it.
		let (mut window, mut whole): (&[E::Unit], bool) = (&[], false);
		let result = loop {
			if window.is_empty() {
				let room = out.len() - o;
				if rest.is_empty() || room == 0 {
					break Ok(o);
				}
				// Native units encode in place. Swapped ones go a block at a
				// time, no more than fits and one more, which shows whether a
				// high surrogate last is paired.
				let len = if E::FOREIGN {
					rest.len().min(room + 1).min(BLOCK)
				} else {
					rest.len()
				};
				window = to_native::<E>(&rest[..len], &mut swapped);
				whole = len == rest.len();
			}
			let (read, written) = E::encode_prefix(window, &mut out[o..]);
			o += written;
			rest = &rest[read..];
			window = &window[read..];
			let Some(&unit) = window.first() else {
				continue;
			};
			match E::stop(window) {
				Stop::Full => break Ok(o),
				// The high surrogate waits for the next input at the end of
				// this one, else for the next window.
				Stop::Cut if whole => {
					self.high = Some(unit);
					rest = &rest[1..];
					break Ok(o);
				},
				Stop::Cut => window = &[],
				Stop::Invalid if !LOSSY => {
					if o == 0 {
						rest = &rest[1..];
						break Err(EncodeError { unit: unit.to_u32() });
					}
					break Ok(o);
				},
				Stop::Invalid => {
					let (read, written) = E::replace_prefix(window, &mut out[o..]);
					if read == 0 {
						break Ok(o);
					}
					o += written;
					rest = &rest[read..];
					window = &window[read..];
				},
			}
		};
		*input = rest;
		result
	}
}

impl<E: StreamEncode> Default for Utf8Encoder<E> {
	fn default() -> Self {
		Self::new()
	}
}

impl<E: StreamEncode> Clone for Utf8Encoder<E> {
	fn clone(&self) -> Self {
		*self
	}
}

impl<E: StreamEncode> Copy for Utf8Encoder<E> {}

impl<E: StreamEncode> fmt::Debug for Utf8Encoder<E> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.debug_struct("Utf8Encoder")
			.field("high", &self.high.map(Unit::to_u32))
			.finish()
	}
}

/// Writes U+FFFD for a known invalid input unit if it fits.
const fn replace_unit(dst: &mut [u8]) -> (usize, usize) {
	let Some(out) = dst.first_chunk_mut::<3>() else {
		return (0, 0);
	};
	out.copy_from_slice(REPLACEMENT_CHARACTER.as_bytes());
	(1, 3)
}

/// Decodes two surrogate payloads into a supplementary scalar.
#[inline(always)]
const fn pair(high: u32, low: u32) -> char {
	let code = 0x10000 + ((high & 0x3ff) << 10 | (low & 0x3ff));
	// SAFETY: two ten-bit payloads plus 0x10000 always give U+10000..=U+10FFFF.
	unsafe { char::from_u32_unchecked(code) }
}

/// `unit` in native order.
#[inline(always)]
fn native<E: Encoding>(unit: E::Unit) -> E::Unit {
	if E::FOREIGN { unit.swap_bytes() } else { unit }
}

/// `units` in native order: themselves, or swapped into `buf`.
#[inline(always)]
fn to_native<'a, E: Encoding>(
	units: &'a [E::Unit],
	buf: &'a mut MaybeUninit<[E::Unit; BLOCK]>,
) -> &'a [E::Unit] {
	if !E::FOREIGN {
		return units;
	}
	let len = units.len().min(BLOCK);
	let ptr = buf.as_mut_ptr().cast::<E::Unit>();
	for (k, &unit) in units[..len].iter().enumerate() {
		// SAFETY: `k < len <= BLOCK`, inside `buf`.
		unsafe { ptr.add(k).write(unit.swap_bytes()) };
	}
	// SAFETY: the loop wrote the first `len` units.
	unsafe { slice::from_raw_parts(ptr, len) }
}

/// The first `len` bytes of `out`, which [`Utf8Encoder::run`] wrote.
fn text(out: &[u8], len: usize) -> &str {
	let bytes = &out[..len];
	debug_assert!(str::from_utf8(bytes).is_ok(), "{bytes:02x?}");
	// SAFETY: `run` writes complete scalars from the validating kernels,
	// plus U+FFFD and pairs reassembled across input chunks.
	unsafe { str::from_utf8_unchecked(bytes) }
}

/// UTF-8 bytes a [`LossyEncoder`] buffers per callback.
const PIECE: usize = 4096;

/// Encodes UTF-16 or UTF-32 pushed in chunks cut anywhere, replacing each
/// ill-formed unit with U+FFFD, and passes the UTF-8 to a callback in `&str`
/// pieces of an inline buffer: no allocation.
///
/// Dropping the encoder ends the input: a high surrogate the last chunk ended
/// with becomes one U+FFFD ([`core::mem::forget`] skips it).
///
/// ```
/// use xutf::{LossyEncoder, Utf16};
///
/// fn string_from_utf16_lossy(input: &[u16]) -> String {
/// 	let mut string = String::new();
/// 	LossyEncoder::<Utf16, _>::new(|s| string.push_str(s)).feed(input);
/// 	string
/// }
///
/// assert_eq!(string_from_utf16_lossy(&[0x61, 0xd800, 0x62, 0xd83e]), "a\u{fffd}b\u{fffd}");
/// ```
pub struct LossyEncoder<E: StreamEncode, F: FnMut(&str)> {
	push_str: F,
	encoder:  Utf8Encoder<E>,
	buffer:   [u8; PIECE],
}

impl<E: StreamEncode, F: FnMut(&str)> LossyEncoder<E, F> {
	/// An encoder that passes its text to `push_str`.
	#[inline]
	pub const fn new(push_str: F) -> Self {
		Self { push_str, encoder: Utf8Encoder::new(), buffer: [0; PIECE] }
	}

	/// Encodes the next chunk of input, pairing a high surrogate the previous
	/// chunk ended with.
	pub fn feed(&mut self, mut input: &[E::Unit]) {
		// Every call makes progress: the buffer fits any character.
		while !input.is_empty() {
			let text = self.encoder.encode_lossy(&mut input, &mut self.buffer);
			if !text.is_empty() {
				(self.push_str)(text);
			}
		}
	}
}

impl<E: StreamEncode, F: FnMut(&str)> Drop for LossyEncoder<E, F> {
	#[inline]
	fn drop(&mut self) {
		if self.encoder.finish().is_err() {
			(self.push_str)(REPLACEMENT_CHARACTER);
		}
	}
}
