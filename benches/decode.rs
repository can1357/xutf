//! Incremental UTF-8 decoding benchmark against the `utf-8` crate, whose API
//! `xutf` reproduces: every operation below is one macro body compiled
//! against both crates.
//!
//! Run: `cargo bench --bench decode`

use rayon::prelude::*;

mod common;
use common::{build_input, measure, print_ratio_table};

common::bench_main!();

const TARGET: usize = 1024 * 1024;

/// Chunk size for chunked feeding: prime, so chunks cut characters.
const CHUNK: usize = 1021;

/// The operations measured, for the crate named `$krate`.
macro_rules! ops {
	($name:ident, $krate:ident) => {
		mod $name {
			use std::{borrow::Cow, io::BufReader};

			use $krate::{BufReadDecoder, DecodeError, LossyDecoder, REPLACEMENT_CHARACTER, decode};

			/// Walks every error of `input` with `decode`.
			pub fn errors(mut input: &[u8]) -> usize {
				let mut errors = 0;
				loop {
					match decode(input) {
						Ok(_) => return errors,
						Err(DecodeError::Incomplete { .. }) => return errors + 1,
						Err(DecodeError::Invalid { remaining_input, .. }) => {
							errors += 1;
							input = remaining_input;
						},
					}
				}
			}

			/// `String::from_utf8_lossy` written with `decode`, as in the
			/// `utf-8` crate's own benchmark.
			pub fn from_utf8_lossy(input: &[u8]) -> Cow<'_, str> {
				let mut result = decode(input);
				if let Ok(text) = result {
					return text.into();
				}
				let mut string = String::with_capacity(input.len() + REPLACEMENT_CHARACTER.len());
				loop {
					match result {
						Ok(text) => {
							string.push_str(text);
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

			/// `from_utf8_lossy` over many short strings.
			pub fn short(inputs: &[&[u8]]) -> usize {
				inputs
					.iter()
					.map(|input| from_utf8_lossy(input).len())
					.sum()
			}

			/// `LossyDecoder` fed `input` in chunks of `chunk` bytes.
			pub fn lossy(input: &[u8], chunk: usize) -> usize {
				let mut string = String::new();
				let mut decoder = LossyDecoder::new(|text: &str| string.push_str(text));
				for chunk in input.chunks(chunk) {
					decoder.feed(chunk);
				}
				drop(decoder);
				string.len()
			}

			/// `BufReadDecoder::read_to_string_lossy` over an 8 KiB `BufReader`.
			pub fn read_to_string(input: &[u8]) -> usize {
				BufReadDecoder::read_to_string_lossy(BufReader::new(input))
					.unwrap()
					.len()
			}

			/// `BufReadDecoder::next_strict` to the end of an 8 KiB `BufReader`.
			pub fn next_strict(input: &[u8]) -> usize {
				let mut decoder = BufReadDecoder::new(BufReader::new(input));
				let mut total = 0;
				while let Some(piece) = decoder.next_strict() {
					total += piece.map_or(1, str::len);
				}
				total
			}
		}
	};
}

ops!(ours, xutf);
ops!(theirs, utf8);

fn inputs() -> Vec<(&'static str, Vec<u8>)> {
	let ascii = build_input("The quick brown fox jumps over the lazy dog. ", TARGET);
	let cyrillic = build_input("Съешь же ещё этих мягких французских булок, да выпей чаю. ", TARGET);
	let mixed = build_input("café Ωμέγα → 世界 🦀 emoji, ascii tail; Straße ", TARGET);
	let cjk = build_input("空間認識能力の育成には、幼少期の遊びが重要である。", TARGET);
	// Mojibake: Latin-1 read as UTF-8, a malformed byte every few words.
	let latin1: Vec<u8> =
		build_input("Le café déjà servi, la fiancée naïve rêve à l'été prochain. ", TARGET)
			.chars()
			.map(|c| u8::try_from(u32::from(c)).unwrap())
			.collect();
	// Valid text with a stray byte every 4 KiB.
	let mut sparse = mixed.clone().into_bytes();
	for byte in sparse.iter_mut().step_by(4096) {
		*byte = 0xff;
	}
	// Worst case: random bytes are mostly malformed sequences.
	let mut seed = 0x243f_6a88_85a3_08d3u64;
	let random: Vec<u8> = std::iter::repeat_with(|| {
		seed = seed
			.wrapping_mul(6364136223846793005)
			.wrapping_add(1442695040888963407);
		(seed >> 33) as u8
	})
	.take(TARGET)
	.collect();
	vec![
		("ascii", ascii.into_bytes()),
		("cyrillic", cyrillic.into_bytes()),
		("mixed 1-4 B", mixed.into_bytes()),
		("cjk 3-byte", cjk.into_bytes()),
		("sparse errors", sparse),
		("latin-1", latin1),
		("random bytes", random),
	]
}

/// The `utf-8` crate's own benchmark inputs: short strings, many malformed.
const SHORT: &[&[u8]] = &[
	b"hello",
	b"\xe0\xb8\xa8\xe0\xb9\x84\xe0\xb8\x97\xe0\xb8\xa2\xe4\xb8\xad\xe5\x8d\x8e",
	b"Vi\xe1\xbb\x87t Nam",
	b"Hello\xC2 There\xFF ",
	b"Hello\xC0\x80 There",
	b"\xE6\x83 Goodbye",
	b"\xF5foo\xF5\x80bar",
	b"\xF5foo\xF5\xC2",
	b"\xF1foo\xF1\x80bar\xF1\x80\x80baz",
	b"\xF4foo\xF4\x80bar\xF4\xBFbaz",
	b"\xF0\x80\x80\x80foo\xF0\x90\x80\x80bar",
	b"\xF0\x90\x80foo",
	b"\xED\xA0\x80foo\xED\xBF\xBFbar",
];

/// One table: `op` on every input, ours then theirs.
fn table(title: &str, inputs: &[(&'static str, Vec<u8>)], op: fn(bool, &[u8]) -> usize) {
	let rows: Vec<_> = inputs
		.par_iter()
		.map(|(name, input)| {
			let ours = measure(input.len(), || op(true, input));
			let theirs = measure(input.len(), || op(false, input));
			(*name, vec![ours, theirs])
		})
		.collect();
	print_ratio_table(title, &["xutf", "utf-8"], &rows);
}

fn run_ratio_table() {
	let inputs = inputs();
	table("decode, every error", &inputs, |us, b| {
		if us {
			ours::errors(b)
		} else {
			theirs::errors(b)
		}
	});
	table("LossyDecoder, one feed", &inputs, |us, b| {
		if us {
			ours::lossy(b, b.len())
		} else {
			theirs::lossy(b, b.len())
		}
	});
	table("LossyDecoder, 1021-byte feeds", &inputs, |us, b| {
		if us {
			ours::lossy(b, CHUNK)
		} else {
			theirs::lossy(b, CHUNK)
		}
	});
	table("BufReadDecoder::read_to_string_lossy", &inputs, |us, b| {
		if us {
			ours::read_to_string(b)
		} else {
			theirs::read_to_string(b)
		}
	});
	table("BufReadDecoder::next_strict", &inputs, |us, b| {
		if us {
			ours::next_strict(b)
		} else {
			theirs::next_strict(b)
		}
	});
	let bytes = SHORT.iter().map(|s| s.len()).sum();
	let row = vec![measure(bytes, || ours::short(SHORT)), measure(bytes, || theirs::short(SHORT))];
	print_ratio_table("from_utf8_lossy via decode, short strings", &["xutf", "utf-8"], &[(
		"utf-8's bench",
		row,
	)]);
}
