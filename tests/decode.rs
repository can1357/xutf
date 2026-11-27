//! `decode`, `Incomplete`, `LossyDecoder` and `BufReadDecoder` against the
//! `utf-8` crate they reproduce and the standard library.
//!
//! The first half is the `utf-8` crate's own test suite; the rest compares
//! every result with that crate's (exactly, piece by piece) and with
//! `String::from_utf8_lossy`, on edge bytes at every SIMD block offset, on
//! random text and on random chunkings of it.

use std::{
	borrow::Cow,
	collections::VecDeque,
	io::{self, BufRead, BufReader},
};

use xutf::{
	BufReadDecoder, BufReadDecoderError, DecodeError, Incomplete, LossyDecoder,
	REPLACEMENT_CHARACTER, decode,
};

/// `str::from_utf8` written with `decode`: the valid length on error.
fn str_from_utf8(input: &[u8]) -> Result<&str, usize> {
	match decode(input) {
		Ok(s) => Ok(s),
		Err(
			DecodeError::Invalid { valid_prefix, .. } | DecodeError::Incomplete { valid_prefix, .. },
		) => Err(valid_prefix.len()),
	}
}

#[test]
fn test_str_from_utf8() {
	assert_eq!(str_from_utf8(b"hello"), Ok("hello"));
	let xs = "ศไทย中华Việt Nam".as_bytes();
	assert_eq!(str_from_utf8(xs), Ok("ศไทย中华Việt Nam"));
	assert!(str_from_utf8(b"hello\xFF").is_err());
}

#[test]
fn test_is_utf8() {
	// Chars of 1, 2, 3, and 4 bytes
	assert!(str_from_utf8("eé€\u{10000}".as_bytes()).is_ok());
	// invalid prefix
	assert!(str_from_utf8(&[0x80]).is_err());
	// invalid 2 byte prefix
	assert!(str_from_utf8(&[0xc0]).is_err());
	assert!(str_from_utf8(&[0xc0, 0x10]).is_err());
	// invalid 3 byte prefix
	assert!(str_from_utf8(&[0xe0]).is_err());
	assert!(str_from_utf8(&[0xe0, 0x10]).is_err());
	assert!(str_from_utf8(&[0xe0, 0xff, 0x10]).is_err());
	// invalid 4 byte prefix
	assert!(str_from_utf8(&[0xf0]).is_err());
	assert!(str_from_utf8(&[0xf0, 0x10]).is_err());
	assert!(str_from_utf8(&[0xf0, 0xff, 0x10]).is_err());
	assert!(str_from_utf8(&[0xf0, 0xff, 0xff, 0x10]).is_err());

	// deny overlong encodings
	assert!(str_from_utf8(&[0xc0, 0x80]).is_err());
	assert!(str_from_utf8(&[0xc0, 0xae]).is_err());
	assert!(str_from_utf8(&[0xe0, 0x80, 0x80]).is_err());
	assert!(str_from_utf8(&[0xe0, 0x80, 0xaf]).is_err());
	assert!(str_from_utf8(&[0xe0, 0x81, 0x81]).is_err());
	assert!(str_from_utf8(&[0xf0, 0x82, 0x82, 0xac]).is_err());
	assert!(str_from_utf8(&[0xf4, 0x90, 0x80, 0x80]).is_err());

	// deny surrogates
	assert!(str_from_utf8(&[0xed, 0xa0, 0x80]).is_err());
	assert!(str_from_utf8(&[0xed, 0xbf, 0xbf]).is_err());

	assert!(str_from_utf8(&[0xc2, 0x80]).is_ok());
	assert!(str_from_utf8(&[0xdf, 0xbf]).is_ok());
	assert!(str_from_utf8(&[0xe0, 0xa0, 0x80]).is_ok());
	assert!(str_from_utf8(&[0xed, 0x9f, 0xbf]).is_ok());
	assert!(str_from_utf8(&[0xee, 0x80, 0x80]).is_ok());
	assert!(str_from_utf8(&[0xef, 0xbf, 0xbf]).is_ok());
	assert!(str_from_utf8(&[0xf0, 0x90, 0x80, 0x80]).is_ok());
	assert!(str_from_utf8(&[0xf4, 0x8f, 0xbf, 0xbf]).is_ok());
}

/// `String::from_utf8_lossy` written with `decode`.
fn string_from_utf8_lossy(input: &[u8]) -> Cow<'_, str> {
	let mut result = decode(input);
	if let Ok(s) = result {
		return s.into();
	}
	let mut string = String::with_capacity(input.len() + REPLACEMENT_CHARACTER.len());
	loop {
		match result {
			Ok(s) => {
				string.push_str(s);
				return string.into();
			},
			Err(DecodeError::Incomplete { valid_prefix, .. }) => {
				string.push_str(valid_prefix);
				string.push_str(REPLACEMENT_CHARACTER);
				return string.into();
			},
			Err(DecodeError::Invalid { valid_prefix, remaining_input, .. }) => {
				string.push_str(valid_prefix);
				string.push_str(REPLACEMENT_CHARACTER);
				result = decode(remaining_input);
			},
		}
	}
}

const DECODED_LOSSY: &[(&[u8], &str)] = &[
	(b"hello", "hello"),
	(b"\xe0\xb8\xa8\xe0\xb9\x84\xe0\xb8\x97\xe0\xb8\xa2\xe4\xb8\xad\xe5\x8d\x8e", "ศไทย中华"),
	(b"Vi\xe1\xbb\x87t Nam", "Việt Nam"),
	(b"Hello\xC2 There\xFF ", "Hello\u{FFFD} There\u{FFFD} "),
	(b"Hello\xC0\x80 There", "Hello\u{FFFD}\u{FFFD} There"),
	(b"\xE6\x83 Goodbye", "\u{FFFD} Goodbye"),
	(b"\xF5foo\xF5\x80bar", "\u{FFFD}foo\u{FFFD}\u{FFFD}bar"),
	(b"\xF5foo\xF5\xC2", "\u{FFFD}foo\u{FFFD}\u{FFFD}"),
	(b"\xF1foo\xF1\x80bar\xF1\x80\x80baz", "\u{FFFD}foo\u{FFFD}bar\u{FFFD}baz"),
	(b"\xF4foo\xF4\x80bar\xF4\xBFbaz", "\u{FFFD}foo\u{FFFD}bar\u{FFFD}\u{FFFD}baz"),
	(b"\xF0\x80\x80\x80foo\xF0\x90\x80\x80bar", "\u{FFFD}\u{FFFD}\u{FFFD}\u{FFFD}foo\u{10000}bar"),
	(b"\xF0\x90\x80foo", "\u{FFFD}foo"),
	// surrogates
	(b"\xED\xA0\x80foo\xED\xBF\xBFbar", "\u{FFFD}\u{FFFD}\u{FFFD}foo\u{FFFD}\u{FFFD}\u{FFFD}bar"),
];

#[test]
fn test_string_from_utf8_lossy() {
	for &(input, expected) in DECODED_LOSSY {
		assert_eq!(string_from_utf8_lossy(input), expected);
	}
}

/// Calls `f` with every way to cut `input` into nonempty chunks.
fn all_partitions(input: &[u8], f: impl Fn(&[&[u8]])) {
	fn inner<'a>(chunks: &mut Vec<&'a [u8]>, input: &'a [u8], f: &impl Fn(&[&[u8]])) {
		if input.is_empty() {
			f(chunks);
		}
		for i in 1..=input.len() {
			chunks.push(&input[..i]);
			inner(chunks, &input[i..], f);
			chunks.pop();
		}
	}
	inner(&mut Vec::new(), input, &f);
}

/// `LossyDecoder` over `chunks`.
fn feed_lossy(chunks: &[&[u8]]) -> String {
	let mut string = String::new();
	let mut decoder = LossyDecoder::new(|s| string.push_str(s));
	for &chunk in chunks {
		decoder.feed(chunk);
	}
	drop(decoder);
	string
}

#[test]
fn test_incremental_decoder() {
	for &(input, expected) in DECODED_LOSSY {
		all_partitions(input, |chunks| assert_eq!(feed_lossy(chunks), expected));
	}
}

#[test]
fn test_bufread_decoder() {
	for &(input, expected) in DECODED_LOSSY {
		all_partitions(input, |chunks| {
			let string = BufReadDecoder::read_to_string_lossy(Chunks::new(chunks)).unwrap();
			assert_eq!(string, expected);
		});
	}
}

/// A reader whose buffer holds one chunk at a time.
struct Chunks<'a>(VecDeque<&'a [u8]>);

impl<'a> Chunks<'a> {
	fn new(chunks: &[&'a [u8]]) -> Self {
		let mut chunks: VecDeque<_> = chunks.iter().copied().collect();
		if chunks.is_empty() {
			chunks.push_back(b"");
		}
		Self(chunks)
	}
}

impl io::Read for Chunks<'_> {
	fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
		unimplemented!()
	}
}

impl BufRead for Chunks<'_> {
	fn fill_buf(&mut self) -> io::Result<&[u8]> {
		Ok(self.0.front().unwrap())
	}

	fn consume(&mut self, bytes: usize) {
		let front = self.0.front_mut().unwrap();
		*front = &front[bytes..];
		if front.is_empty() && self.0.len() > 1 {
			self.0.pop_front();
		}
	}
}

#[test]
fn incomplete_completes_across_chunks() {
	let Err(DecodeError::Incomplete { valid_prefix, mut incomplete_suffix }) = decode(b"ab\xf0\x9f")
	else {
		panic!("cut-off emoji must be incomplete");
	};
	assert_eq!(valid_prefix, "ab");
	assert_eq!(incomplete_suffix.try_complete(b"\xa6"), None);
	assert_eq!(incomplete_suffix.try_complete(b"\x80z"), Some((Ok("🦀"), &b"z"[..])));
	assert!(incomplete_suffix.is_empty());

	// A byte that cannot continue the character is left for the next decode.
	let mut held = Incomplete::new(b"\xe4");
	assert_eq!(held.try_complete(b"Az"), Some((Err(&b"\xe4"[..]), &b"Az"[..])));
}

#[test]
fn lossy_decoder_replaces_a_character_cut_off_at_the_end() {
	assert_eq!(feed_lossy(&[b"ok\xe4\xb8"]), "ok\u{fffd}");
	let mut string = String::new();
	let mut decoder = LossyDecoder::new(|s| string.push_str(s));
	decoder.feed(b"ok\xe4");
	std::mem::forget(decoder);
	assert_eq!(string, "ok");
}

#[test]
fn bufread_decoder_reports_reader_errors() {
	struct Failing;
	impl io::Read for Failing {
		fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
			Err(io::ErrorKind::BrokenPipe.into())
		}
	}
	let mut decoder = BufReadDecoder::new(BufReader::new(Failing));
	let Some(Err(BufReadDecoderError::Io(error))) = decoder.next_strict() else {
		panic!("the reader's error must come through");
	};
	assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
	assert!(BufReadDecoder::read_to_string_lossy(BufReader::new(Failing)).is_err());
}

/// A decode result, comparable across the two crates.
#[derive(Debug, PartialEq)]
enum Decoded<'a> {
	Valid(&'a str),
	Invalid { valid: &'a str, sequence: &'a [u8], rest: &'a [u8] },
	Incomplete { valid: &'a str, suffix: Vec<u8> },
}

macro_rules! decoded {
	($krate:ident, $input:expr) => {
		match $krate::decode($input) {
			Ok(text) => Decoded::Valid(text),
			Err($krate::DecodeError::Invalid { valid_prefix, invalid_sequence, remaining_input }) => {
				Decoded::Invalid {
					valid:    valid_prefix,
					sequence: invalid_sequence,
					rest:     remaining_input,
				}
			},
			Err($krate::DecodeError::Incomplete { valid_prefix, incomplete_suffix }) => {
				Decoded::Incomplete {
					valid:  valid_prefix,
					suffix: incomplete_suffix.buffer[..usize::from(incomplete_suffix.buffer_len)]
						.to_vec(),
				}
			},
		}
	};
}

/// Walks every error of `input` with both crates, then completes a cut-off
/// character from `next` with both.
fn check(input: &[u8], next: &[u8]) {
	let mut ours = input;
	let mut theirs = input;
	loop {
		let (a, b) = (decoded!(xutf, ours), decoded!(utf8, theirs));
		assert_eq!(a, b, "{input:02x?}");
		match (a, decode(ours), utf8::decode(theirs)) {
			(Decoded::Invalid { rest, .. }, ..) => (ours, theirs) = (rest, rest),
			(
				Decoded::Incomplete { .. },
				Err(DecodeError::Incomplete { mut incomplete_suffix, .. }),
				Err(utf8::DecodeError::Incomplete { incomplete_suffix: mut theirs, .. }),
			) => {
				for chunk in next.chunks(2) {
					let (a, b) = (incomplete_suffix.try_complete(chunk), theirs.try_complete(chunk));
					assert_eq!(a, b, "{input:02x?} then {next:02x?}");
					if a.is_some() {
						break;
					}
				}
				return;
			},
			_ => return,
		}
	}
}

/// A xorshift generator: `next(bound)` is below `bound`.
fn rng(mut seed: u64) -> impl FnMut(usize) -> usize {
	move |bound| {
		seed ^= seed << 13;
		seed ^= seed >> 7;
		seed ^= seed << 17;
		(seed % bound as u64) as usize
	}
}

/// Bytes where UTF-8's rules change.
const EDGES: [u8; 25] = [
	0x00, 0x41, 0x7f, 0x80, 0x8f, 0x90, 0x9f, 0xa0, 0xbf, 0xc0, 0xc1, 0xc2, 0xdf, 0xe0, 0xe1, 0xec,
	0xed, 0xee, 0xef, 0xf0, 0xf1, 0xf3, 0xf4, 0xf5, 0xff,
];

#[test]
fn edge_sequences_decode_as_the_utf8_crate_at_every_block_offset() {
	let mut buffer = Vec::new();
	for &a in &EDGES {
		for &b in &EDGES {
			for &c in &EDGES {
				// Across the scalar head, the 16- and 64-byte steps and the
				// scalar tail, followed by more text or cut short.
				for (offset, tail) in
					[(0, ""), (13, "中🙂"), (30, "é"), (31, ""), (33, "xé"), (61, "é中"), (77, "")]
				{
					buffer.clear();
					buffer.resize(offset, b'a');
					buffer.extend_from_slice(&[a, b, c]);
					buffer.extend_from_slice(tail.as_bytes());
					check(&buffer, &[c, b, a, 0x80, 0xbf]);
					buffer.resize(100, b'z');
					check(&buffer, b"");
				}
			}
		}
	}
}

/// Random text: characters of every length, cut-off characters and stray
/// bytes.
fn random_text(next: &mut impl FnMut(usize) -> usize, len: usize) -> Vec<u8> {
	const PIECES: [&[u8]; 10] = [
		b"a",
		b"text ",
		"é".as_bytes(),
		"中".as_bytes(),
		"🦀".as_bytes(),
		b"\xe4\xb8",
		b"\xf0\x9f",
		b"\xc3",
		b"\xff",
		b"\x80",
	];
	let mut text = Vec::with_capacity(len + 8);
	while text.len() < len {
		match next(4) {
			0 => text.push(next(256) as u8),
			_ => text.extend_from_slice(PIECES[next(PIECES.len())]),
		}
	}
	text
}

/// `input` cut into random nonempty chunks: an empty one ends a reader.
fn random_chunks<'a>(next: &mut impl FnMut(usize) -> usize, mut input: &'a [u8]) -> Vec<&'a [u8]> {
	let mut chunks = Vec::new();
	while !input.is_empty() {
		let (chunk, rest) = input.split_at(next(input.len().min(70)) + 1);
		chunks.push(chunk);
		input = rest;
	}
	chunks
}

#[test]
fn random_text_decodes_as_the_utf8_crate_and_std() {
	let mut next = rng(0x9e37_79b9_7f4a_7c15);
	for round in 0..4000 {
		let len = next(300);
		let text = random_text(&mut next, len);
		let more = random_text(&mut next, 6);
		check(&text, &more);
		let expected = String::from_utf8_lossy(&text);
		assert_eq!(string_from_utf8_lossy(&text), expected);

		let chunks = random_chunks(&mut next, &text);
		// Empty chunks between them change nothing.
		let fed: Vec<&[u8]> = chunks.iter().flat_map(|&chunk| [chunk, b""]).collect();
		assert_eq!(feed_lossy(&fed), expected, "round {round}");
		assert_eq!(
			BufReadDecoder::read_to_string_lossy(Chunks::new(&chunks)).unwrap(),
			expected,
			"round {round}"
		);

		// `next_strict` hands out the same pieces as the `utf-8` crate.
		let mut ours = BufReadDecoder::new(Chunks::new(&chunks));
		let mut theirs = utf8::BufReadDecoder::new(Chunks::new(&chunks));
		loop {
			let a = ours.next_strict().map(|piece| {
				piece.map_err(|error| match error {
					BufReadDecoderError::InvalidByteSequence(bytes) => bytes.to_vec(),
					BufReadDecoderError::Io(error) => panic!("{error}"),
				})
			});
			let b = theirs.next_strict().map(|piece| {
				piece.map_err(|error| match error {
					utf8::BufReadDecoderError::InvalidByteSequence(bytes) => bytes.to_vec(),
					utf8::BufReadDecoderError::Io(error) => panic!("{error}"),
				})
			});
			assert_eq!(a, b, "round {round}: {chunks:02x?}");
			if a.is_none() {
				break;
			}
		}
	}
}

#[test]
fn small_reader_buffers_split_characters_like_the_utf8_crate() {
	let mut next = rng(0x2545_f491_4f6c_dd1d);
	for capacity in 1..=5 {
		for _ in 0..300 {
			let len = next(120);
			let text = random_text(&mut next, len);
			let collect = |pieces: &mut dyn FnMut() -> Option<Result<String, Vec<u8>>>| {
				std::iter::from_fn(pieces).collect::<Vec<_>>()
			};
			let mut ours = BufReadDecoder::new(BufReader::with_capacity(capacity, &text[..]));
			let mut theirs = utf8::BufReadDecoder::new(BufReader::with_capacity(capacity, &text[..]));
			let a = collect(&mut || {
				ours.next_strict().map(|piece| {
					piece.map(str::to_owned).map_err(|error| match error {
						BufReadDecoderError::InvalidByteSequence(bytes) => bytes.to_vec(),
						BufReadDecoderError::Io(error) => panic!("{error}"),
					})
				})
			});
			let b = collect(&mut || {
				theirs.next_strict().map(|piece| {
					piece.map(str::to_owned).map_err(|error| match error {
						utf8::BufReadDecoderError::InvalidByteSequence(bytes) => bytes.to_vec(),
						utf8::BufReadDecoderError::Io(error) => panic!("{error}"),
					})
				})
			});
			assert_eq!(a, b, "capacity {capacity}: {text:02x?}");
		}
	}
}
