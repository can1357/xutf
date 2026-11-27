//! Incremental, zero-copy UTF-8 decoding with error handling: the API of the
//! `utf-8` crate, on [`valid_prefix`](crate::valid_prefix)'s SIMD validation.
//!
//! [`decode`] splits a buffer at what stops its valid prefix: a malformed
//! sequence, replaced by one U+FFFD in lossy decoding, or a character the
//! buffer ends in the middle of, held in an [`Incomplete`] until the next
//! buffer completes it. [`LossyDecoder`] pushes the text of chunked input to
//! a callback, [`BufReadDecoder`] pulls it from a [`BufRead`]; both hand out
//! `&str` pieces of the input itself. Malformed input is split into maximal
//! subparts, as Unicode recommends and [`String::from_utf8_lossy`] does.
//!
//! ```
//! let mut text = String::new();
//! let mut decoder = xutf::LossyDecoder::new(|piece| text.push_str(piece));
//! decoder.feed(b"caf\xc3");
//! decoder.feed(b"\xa9 \xff!");
//! drop(decoder);
//! assert_eq!(text, "café \u{fffd}!");
//! ```

use core::{fmt, str};
use std::{
	error::Error,
	io::{self, BufRead},
};

use crate::valid::valid_run;

/// U+FFFD, which lossy decoding inserts for each malformed sequence.
pub const REPLACEMENT_CHARACTER: &str = "\u{fffd}";

/// Why [`decode`] stopped before the end of its input.
#[derive(Clone, Copy, Debug)]
pub enum DecodeError<'a> {
	/// A malformed sequence: lossy decoding takes `valid_prefix`, then
	/// [`REPLACEMENT_CHARACTER`], then decodes `remaining_input`.
	Invalid {
		valid_prefix:     &'a str,
		/// The maximal subpart that stands for one U+FFFD: 1 to 3 bytes.
		invalid_sequence: &'a [u8],
		remaining_input:  &'a [u8],
	},
	/// The input ends in the middle of a character: pass the next input to
	/// [`Incomplete::try_complete`]. At the end of the stream the held bytes
	/// are malformed, one U+FFFD.
	Incomplete { valid_prefix: &'a str, incomplete_suffix: Incomplete },
}

impl fmt::Display for DecodeError<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match *self {
			Self::Invalid { valid_prefix, invalid_sequence, remaining_input } => write!(
				f,
				"found invalid byte sequence {invalid_sequence:02x?} after {} valid bytes, followed \
				 by {} more unprocessed bytes",
				valid_prefix.len(),
				remaining_input.len()
			),
			Self::Incomplete { valid_prefix, incomplete_suffix } => write!(
				f,
				"found incomplete byte sequence {:02x?} after {} bytes",
				incomplete_suffix.bytes(),
				valid_prefix.len()
			),
		}
	}
}

impl Error for DecodeError<'_> {}

/// The 1 to 3 bytes of a character an input ended in the middle of, held for
/// the next input to complete.
#[derive(Clone, Copy, Debug)]
pub struct Incomplete {
	/// The held bytes are `buffer[..buffer_len]`.
	pub buffer:     [u8; 4],
	pub buffer_len: u8,
}

impl Incomplete {
	/// Holds nothing.
	#[must_use]
	#[inline]
	pub const fn empty() -> Self {
		Self { buffer: [0; 4], buffer_len: 0 }
	}

	/// Whether nothing is held.
	#[must_use]
	#[inline]
	pub const fn is_empty(&self) -> bool {
		self.buffer_len == 0
	}

	/// Holds `bytes`.
	///
	/// # Panics
	///
	/// When `bytes` is longer than 4.
	#[must_use]
	#[inline]
	pub fn new(bytes: &[u8]) -> Self {
		let mut buffer = [0; 4];
		buffer[..bytes.len()].copy_from_slice(bytes);
		Self { buffer, buffer_len: bytes.len() as u8 }
	}

	/// Completes the held character from the start of `input`.
	///
	/// - `None`: `input` ended first; call again with the next input. At the end
	///   of the stream the held bytes are malformed.
	/// - `Some((result, remaining_input))`: done, holding nothing. `result` is
	///   the completed text, or the malformed sequence to replace with U+FFFD;
	///   decoding resumes at `remaining_input`.
	///
	/// ```
	/// let xutf::DecodeError::Incomplete { mut incomplete_suffix, .. } =
	/// 	xutf::decode(b"a\xe4\xb8").unwrap_err()
	/// else {
	/// 	unreachable!()
	/// };
	/// let (text, rest) = incomplete_suffix.try_complete(b"\xad!").unwrap();
	/// assert_eq!((text, rest), (Ok("中!"), &b""[..]));
	/// ```
	#[allow(clippy::type_complexity, reason = "the `utf-8` crate's signature")]
	pub fn try_complete<'input>(
		&mut self,
		input: &'input [u8],
	) -> Option<(Result<&str, &[u8]>, &'input [u8])> {
		let (consumed, valid) = self.try_complete_offsets(input);
		let valid = valid?;
		let bytes = self.take_buffer();
		let result = if valid {
			// SAFETY: `try_complete_offsets` decoded the held bytes as valid.
			Ok(unsafe { str::from_utf8_unchecked(bytes) })
		} else {
			Err(bytes)
		};
		Some((result, &input[consumed..]))
	}

	/// The held bytes.
	fn bytes(&self) -> &[u8] {
		&self.buffer[..usize::from(self.buffer_len)]
	}

	/// The held bytes, holding nothing after.
	#[inline]
	fn take_buffer(&mut self) -> &[u8] {
		let len = usize::from(self.buffer_len);
		self.buffer_len = 0;
		&self.buffer[..len]
	}

	/// Appends what fits of `input` and decodes the result: how many bytes of
	/// `input` the held ones now end with, and `None` while they are still
	/// incomplete, else whether they are valid text (otherwise one malformed
	/// sequence).
	fn try_complete_offsets(&mut self, input: &[u8]) -> (usize, Option<bool>) {
		let held = usize::from(self.buffer_len);
		let copied = (self.buffer.len() - held).min(input.len());
		self.buffer[held..held + copied].copy_from_slice(&input[..copied]);
		let spliced = &self.buffer[..held + copied];
		let (len, valid) = match decode(spliced) {
			Ok(text) => (text.len(), Some(true)),
			Err(DecodeError::Invalid { valid_prefix: "", invalid_sequence, .. }) => {
				(invalid_sequence.len(), Some(false))
			},
			Err(DecodeError::Incomplete { valid_prefix: "", .. }) => (spliced.len(), None),
			Err(
				DecodeError::Invalid { valid_prefix, .. }
				| DecodeError::Incomplete { valid_prefix, .. },
			) => (valid_prefix.len(), Some(true)),
		};
		self.buffer_len = len as u8;
		// Held bytes that were never one incomplete character (built by hand)
		// may end before the copied ones start.
		(len.saturating_sub(held), valid)
	}
}

/// Splits `input` at its first malformed or cut-off sequence, zero-copy.
///
/// # Errors
///
/// - [`DecodeError::Invalid`] at a malformed sequence.
/// - [`DecodeError::Incomplete`] when `input` ends in the middle of a
///   character.
///
/// ```
/// use xutf::DecodeError;
///
/// assert_eq!(xutf::decode("héllo".as_bytes()).unwrap(), "héllo");
/// let Err(DecodeError::Invalid { valid_prefix, invalid_sequence, remaining_input }) =
/// 	xutf::decode(b"ab\xe4\xb8z")
/// else {
/// 	unreachable!()
/// };
/// assert_eq!(
/// 	(valid_prefix, invalid_sequence, remaining_input),
/// 	("ab", &b"\xe4\xb8"[..], &b"z"[..])
/// );
/// ```
#[inline]
pub fn decode(input: &[u8]) -> Result<&str, DecodeError<'_>> {
	let (valid, malformed) = valid_run(input);
	let rest = &input[valid.len()..];
	if rest.is_empty() {
		return Ok(valid);
	}
	if malformed == 0 {
		return Err(DecodeError::Incomplete {
			valid_prefix:      valid,
			incomplete_suffix: Incomplete::new(rest),
		});
	}
	let (invalid_sequence, remaining_input) = rest.split_at(malformed);
	Err(DecodeError::Invalid { valid_prefix: valid, invalid_sequence, remaining_input })
}

/// Decodes UTF-8 pushed in chunks cut anywhere, replacing each malformed
/// sequence with U+FFFD, and passes the text to a callback in `&str` pieces
/// of the chunks themselves.
///
/// Dropping the decoder ends the input: a character the last chunk cut off
/// becomes one U+FFFD ([`core::mem::forget`] skips it).
///
/// ```
/// fn string_from_utf8_lossy(input: &[u8]) -> String {
/// 	let mut string = String::new();
/// 	xutf::LossyDecoder::new(|s| string.push_str(s)).feed(input);
/// 	string
/// }
///
/// assert_eq!(string_from_utf8_lossy(b"a\xffb\xe4\xb8"), "a\u{fffd}b\u{fffd}");
/// ```
pub struct LossyDecoder<F: FnMut(&str)> {
	push_str:   F,
	incomplete: Incomplete,
}

impl<F: FnMut(&str)> LossyDecoder<F> {
	/// A decoder that passes its text to `push_str`.
	#[inline]
	pub const fn new(push_str: F) -> Self {
		Self { push_str, incomplete: Incomplete::empty() }
	}

	/// Decodes the next chunk of input, completing a character the previous
	/// chunk cut off.
	pub fn feed(&mut self, mut input: &[u8]) {
		if !self.incomplete.is_empty() {
			match self.incomplete.try_complete(input) {
				Some((Ok(text), rest)) => {
					(self.push_str)(text);
					input = rest;
				},
				Some((Err(_), rest)) => {
					(self.push_str)(REPLACEMENT_CHARACTER);
					input = rest;
				},
				None => return,
			}
		}
		loop {
			let (valid, error) = match decode(input) {
				Ok(text) => (text, None),
				Err(DecodeError::Invalid { valid_prefix, remaining_input, .. }) => {
					(valid_prefix, Some(remaining_input))
				},
				Err(DecodeError::Incomplete { valid_prefix, incomplete_suffix }) => {
					self.incomplete = incomplete_suffix;
					(valid_prefix, None)
				},
			};
			if !valid.is_empty() {
				(self.push_str)(valid);
			}
			let Some(rest) = error else { return };
			(self.push_str)(REPLACEMENT_CHARACTER);
			input = rest;
		}
	}
}

impl<F: FnMut(&str)> Drop for LossyDecoder<F> {
	#[inline]
	fn drop(&mut self) {
		if !self.incomplete.is_empty() {
			(self.push_str)(REPLACEMENT_CHARACTER);
		}
	}
}

/// What [`BufReadDecoder::next_strict`] yields instead of text.
#[derive(Debug)]
pub enum BufReadDecoderError<'a> {
	/// A malformed sequence, or a character the stream ends in the middle
	/// of: one U+FFFD in lossy decoding ([`BufReadDecoderError::lossy`]).
	InvalidByteSequence(&'a [u8]),
	/// The reader failed.
	Io(io::Error),
}

impl BufReadDecoderError<'_> {
	/// [`REPLACEMENT_CHARACTER`] for a malformed sequence.
	///
	/// # Errors
	///
	/// The reader's error, for [`BufReadDecoderError::Io`].
	pub fn lossy(self) -> io::Result<&'static str> {
		match self {
			Self::InvalidByteSequence(_) => Ok(REPLACEMENT_CHARACTER),
			Self::Io(error) => Err(error),
		}
	}
}

impl fmt::Display for BufReadDecoderError<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Self::InvalidByteSequence(bytes) => write!(f, "invalid byte sequence: {bytes:02x?}"),
			Self::Io(error) => write!(f, "underlying bytestream error: {error}"),
		}
	}
}

impl Error for BufReadDecoderError<'_> {
	fn source(&self) -> Option<&(dyn Error + 'static)> {
		match self {
			Self::InvalidByteSequence(_) => None,
			Self::Io(error) => Some(error),
		}
	}
}

/// Decodes a [`BufRead`] stream as UTF-8, in `&str` pieces of the reader's
/// own buffer.
///
/// ```
/// use std::io::BufReader;
///
/// let mut decoder = xutf::BufReadDecoder::new(BufReader::new(&b"ok\xff"[..]));
/// assert_eq!(decoder.next_strict().unwrap().unwrap(), "ok");
/// assert!(decoder.next_strict().unwrap().is_err());
/// assert!(decoder.next_strict().is_none());
/// ```
pub struct BufReadDecoder<B: BufRead> {
	buf_read:       B,
	/// Bytes of the reader's buffer handed out, consumed on the next call.
	bytes_consumed: usize,
	/// The length of the malformed sequence the buffer starts with after
	/// that, found with the text before it; 0 if not known.
	malformed:      usize,
	incomplete:     Incomplete,
}

impl<B: BufRead> BufReadDecoder<B> {
	/// A decoder reading from `buf_read`.
	pub const fn new(buf_read: B) -> Self {
		Self { buf_read, bytes_consumed: 0, malformed: 0, incomplete: Incomplete::empty() }
	}

	/// Reads `buf_read` to the end, replacing each malformed sequence with
	/// U+FFFD: to [`io::Read::read_to_string`] what
	/// [`String::from_utf8_lossy`] is to [`String::from_utf8`].
	///
	/// # Errors
	///
	/// The first error of the reader.
	pub fn read_to_string_lossy(mut buf_read: B) -> io::Result<String> {
		let mut string = String::new();
		let mut decoder = LossyDecoder::new(|text: &str| string.push_str(text));
		loop {
			let buf = buf_read.fill_buf()?;
			if buf.is_empty() {
				break;
			}
			decoder.feed(buf);
			let len = buf.len();
			buf_read.consume(len);
		}
		drop(decoder);
		Ok(string)
	}

	/// [`BufReadDecoder::next_strict`], with each malformed sequence replaced
	/// by U+FFFD.
	pub fn next_lossy(&mut self) -> Option<io::Result<&str>> {
		self
			.next_strict()
			.map(|result| result.or_else(|error| error.lossy()))
	}

	/// Decodes and consumes the next piece of the stream: text, or one
	/// malformed sequence. `None` at the end of the stream.
	///
	/// Like [`Iterator::next`], but each piece borrows the decoder, so it must
	/// be used or copied before the next call.
	pub fn next_strict(&mut self) -> Option<Result<&str, BufReadDecoderError<'_>>> {
		// Settles a character cut off at the end of the reader's buffer; what
		// it returns borrows `self.incomplete`, never the buffer.
		loop {
			if self.bytes_consumed > 0 {
				self.buf_read.consume(self.bytes_consumed);
				self.bytes_consumed = 0;
			}
			let buf = match self.buf_read.fill_buf() {
				Ok(buf) => buf,
				Err(error) => return Some(Err(BufReadDecoderError::Io(error))),
			};
			if self.incomplete.is_empty() {
				if buf.is_empty() {
					return None;
				}
				// Only a buffer that is all of one cut-off character waits for
				// the next one.
				if self.malformed > 0
					|| buf.len() >= self.incomplete.buffer.len()
					|| !matches!(valid_run(buf), ("", 0))
				{
					break;
				}
				self.incomplete = Incomplete::new(buf);
				self.bytes_consumed = buf.len();
				continue;
			}
			if buf.is_empty() {
				// The stream ends in the middle of a character.
				return Some(Err(BufReadDecoderError::InvalidByteSequence(
					self.incomplete.take_buffer(),
				)));
			}
			let (consumed, valid) = self.incomplete.try_complete_offsets(buf);
			self.bytes_consumed = consumed;
			let Some(valid) = valid else { continue };
			let bytes = self.incomplete.take_buffer();
			return Some(if valid {
				// SAFETY: `try_complete_offsets` decoded the held bytes as valid.
				Ok(unsafe { str::from_utf8_unchecked(bytes) })
			} else {
				Err(BufReadDecoderError::InvalidByteSequence(bytes))
			});
		}
		// The buffer starts at a character boundary. Borrowing it again ends
		// the loop's borrow; everything returned is decoded from this one.
		let buf = match self.buf_read.fill_buf() {
			Ok(buf) => buf,
			Err(error) => return Some(Err(BufReadDecoderError::Io(error))),
		};
		let known = core::mem::take(&mut self.malformed);
		if known > 0
			&& let Some(bytes) = buf.get(..known)
		{
			self.bytes_consumed = known;
			return Some(Err(BufReadDecoderError::InvalidByteSequence(bytes)));
		}
		let (valid, malformed) = valid_run(buf);
		if !valid.is_empty() {
			self.bytes_consumed = valid.len();
			self.malformed = malformed;
			return Some(Ok(valid));
		}
		// Only a reader whose buffer changed between the two borrows gets an
		// empty buffer or a lone cut-off character here; the latter is
		// malformed.
		let len = if malformed > 0 { malformed } else { buf.len() };
		if len == 0 {
			return None;
		}
		self.bytes_consumed = len;
		Some(Err(BufReadDecoderError::InvalidByteSequence(&buf[..len])))
	}
}
