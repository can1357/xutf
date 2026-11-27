//! UTF-16/32 → UTF-8, GB/s of source units in bytes. `cargo bench --bench
//! encode`.

use std::hint::black_box;

use xutf::{LossyEncoder, Utf8Encoder, Utf16, Utf32};

mod common;
use common::{build_input, measure, print_ratio_table};

common::bench_main!();

/// Odd, so feeding chunks cuts pairs at different offsets.
const CHUNK: usize = 1021;
const TARGET: usize = 64 * 1024;

/// Reference streaming conversion using the UTF-16 slice primitive, which by
/// itself replaces a high surrogate at the end of each chunk. Retain it in
/// the original input until the next feed.
fn rs_feeds(input: &[u16]) -> String {
	let mut text = String::new();
	let mut scratch = [0; (CHUNK + 1) * 3];
	let mut start = 0;
	for (index, chunk) in input.chunks(CHUNK).enumerate() {
		let boundary = index * CHUNK + chunk.len();
		let hold = boundary < input.len() && input[boundary - 1] & 0xfc00 == 0xd800;
		let end = boundary - usize::from(hold);
		let len = encoding_rs::mem::convert_utf16_to_utf8(&input[start..end], &mut scratch);
		// SAFETY: encoding_rs writes valid UTF-8, substituting U+FFFD.
		text.push_str(unsafe { std::str::from_utf8_unchecked(&scratch[..len]) });
		start = end;
	}
	text
}

fn xutf_feeds(input: &[u16]) -> String {
	let mut text = String::new();
	let mut encoder = LossyEncoder::<Utf16, _>::new(|piece| text.push_str(piece));
	for chunk in input.chunks(CHUNK) {
		encoder.feed(chunk);
	}
	drop(encoder);
	text
}

fn run_ratio_table() {
	let mut strict16 = Vec::new();
	let mut strict32 = Vec::new();
	let mut streaming = Vec::new();
	for (label, seed) in [
		("ascii", "A paragraph with digits 1234. "),
		("cyrillic", "Съешь же ещё этих мягких французских булок. "),
		("mixed", "café Ωμέγα → 世界 🦀 emoji, ascii tail; Straße "),
		("cjk", "空間認識能力の育成には、幼少期の遊びが重要である。"),
		("emoji", "🦀🎉🙂👍🏽🚀✨🔥💯 ok "),
		("lone halves", "中🦀a🦀b"),
	] {
		let text = build_input(seed, TARGET);
		let mut units: Vec<_> = text.encode_utf16().collect();
		let n = size_of_val(units.as_slice());
		if label == "lone halves" {
			for u in units.iter_mut().step_by(11) {
				*u = 0xdc00;
			}
			units.push(0xd800);
		} else {
			let mut out = vec![0; 3 * units.len()];
			let ours = measure(n, || {
				let mut src = black_box(units.as_slice());
				let written = Utf8Encoder::<Utf16>::new()
					.encode(&mut src, &mut out)
					.unwrap();
				black_box(written).len()
			});
			let simd = measure(n, || {
				// SAFETY: `out` fits the worst case of 3 bytes per unit and is
				// disjoint.
				let written = unsafe {
					simdutf::convert_utf16_to_utf8(
						black_box(units.as_ptr()),
						units.len(),
						out.as_mut_ptr(),
					)
				};
				black_box(&out[..written]).len()
			});
			strict16.push((label, vec![ours, simd]));

			let scalars: Vec<u32> = text.chars().map(u32::from).collect();
			let n = size_of_val(scalars.as_slice());
			let mut out = vec![0; n];
			let ours = measure(n, || {
				let mut src = black_box(scalars.as_slice());
				let written = Utf8Encoder::<Utf32>::new()
					.encode(&mut src, &mut out)
					.unwrap();
				black_box(written).len()
			});
			let simd = measure(n, || {
				// SAFETY: `out` fits four bytes per unit and is disjoint.
				let written = unsafe {
					simdutf::convert_utf32_to_utf8(
						black_box(scalars.as_ptr()),
						scalars.len(),
						out.as_mut_ptr(),
					)
				};
				black_box(&out[..written]).len()
			});
			strict32.push((label, vec![ours, simd]));
		}
		assert_eq!(xutf_feeds(&units), rs_feeds(&units));
		let bytes = size_of_val(units.as_slice());
		let ours = measure(bytes, || black_box(xutf_feeds(black_box(&units))).len());
		let rs = measure(bytes, || black_box(rs_feeds(black_box(&units))).len());
		streaming.push((label, vec![ours, rs]));
	}
	print_ratio_table(
		"UTF-16 → String, 1021-unit lossy feeds",
		&["xutf", "encoding_rs"],
		&streaming,
	);
	print_ratio_table("UTF-16 → UTF-8, strict", &["xutf", "simdutf"], &strict16);
	print_ratio_table("UTF-32 → UTF-8, strict", &["xutf", "simdutf"], &strict32);
}
