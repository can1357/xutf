//! `Utf8Encoder` and `LossyEncoder` against the standard library's UTF-16
//! and UTF-32 decoding, with input and output cut everywhere.

use xutf::{LossyEncoder, Utf8Encoder, Utf16, Utf16Be, Utf16Le, Utf32, Utf32Be};

/// The standard library's lossy UTF-16 decoding.
fn std_lossy16(units: &[u16]) -> String {
	String::from_utf16_lossy(units)
}

/// The standard library's strict UTF-16 decoding: the text before the first
/// lone surrogate, and that surrogate.
fn std_strict16(units: &[u16]) -> (String, Option<u16>) {
	let mut text = String::new();
	for c in char::decode_utf16(units.iter().copied()) {
		match c {
			Ok(c) => text.push(c),
			Err(e) => return (text, Some(e.unpaired_surrogate())),
		}
	}
	(text, None)
}

/// `LossyEncoder` fed `units` in the given chunk lengths, cycled.
fn lossy16(units: &[u16], chunks: &[usize]) -> String {
	let mut text = String::new();
	let mut encoder = LossyEncoder::<Utf16, _>::new(|s| text.push_str(s));
	let mut rest = units;
	for &len in chunks.iter().cycle() {
		if rest.is_empty() {
			break;
		}
		let (chunk, after) = rest.split_at(len.min(rest.len()));
		encoder.feed(chunk);
		rest = after;
	}
	drop(encoder);
	text
}

/// `Utf8Encoder::encode` over `units` cut into `chunks`, into an output of
/// `cap` bytes: the text up to the first error, and the error.
fn strict16(units: &[u16], chunks: &[usize], cap: usize) -> (String, Option<u32>) {
	let mut encoder = Utf8Encoder::<Utf16>::new();
	let mut out = vec![0; cap];
	let mut text = String::new();
	let mut rest = units;
	for &len in chunks.iter().cycle() {
		if rest.is_empty() {
			break;
		}
		let (mut chunk, after) = rest.split_at(len.min(rest.len()));
		while !chunk.is_empty() {
			match encoder.encode(&mut chunk, &mut out) {
				Ok(piece) => text.push_str(piece),
				Err(e) => return (text, Some(e.unit())),
			}
		}
		rest = after;
	}
	(text, encoder.finish().err().map(|e| e.unit()))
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

/// Units mixing ASCII, BMP, pairs and lone surrogates of both halves.
fn random16(next: &mut impl FnMut(usize) -> usize, len: usize) -> Vec<u16> {
	const PICKS: [u16; 12] =
		[0x41, 0x7f, 0x80, 0x7ff, 0x800, 0x4e2d, 0xd7ff, 0xe000, 0xffff, 0xd83e, 0xdd80, 0xdbff];
	(0..len)
		.map(|_| match next(8) {
			0..=3 => b'a' as u16 + next(26) as u16,
			4 => 0x4e00 + next(0x5000) as u16,
			_ => PICKS[next(PICKS.len())],
		})
		.collect()
}

#[test]
fn every_partition_of_short_inputs_matches_std() {
	let cases: [&[u16]; 9] = [
		&[0x61, 0xd83e, 0xdd80, 0x62],
		&[0xd83e],
		&[0xdd80, 0xd83e],
		&[0xd83e, 0xd83e, 0xdd80],
		&[0xd83e, 0x61, 0xdd80],
		&[0x4e2d, 0xd800, 0xdc00, 0xdbff, 0xdfff],
		&[0xe9, 0xdc00, 0xdc00, 0xd800],
		&[0xd800, 0xd800, 0xd800],
		&[0x80, 0x800, 0xffff, 0xd800, 0xdfff],
	];
	for units in cases {
		let lossy = std_lossy16(units);
		let strict = std_strict16(units);
		// Every way of cutting the input, as a bitmask of cut points.
		for cuts in 0..1u32 << (units.len() - 1) {
			let mut chunks = Vec::new();
			let mut len = 1;
			for at in 0..units.len() - 1 {
				if cuts >> at & 1 == 1 {
					chunks.push(len);
					len = 0;
				}
				len += 1;
			}
			chunks.push(len);
			assert_eq!(lossy16(units, &chunks), lossy, "{units:04x?} {chunks:?}");
			let (text, error) = strict16(units, &chunks, 4);
			assert_eq!((text, error), (strict.0.clone(), strict.1.map(u32::from)), "{units:04x?}");
		}
	}
}

#[test]
fn random_text_matches_std_across_blocks_and_outputs() {
	let mut next = rng(0x9e37_79b9_7f4a_7c15);
	for round in 0..300 {
		let len = [1, 31, 32, 33, 63, 64, 65, 4095, 4096, 4097, 9000][round % 11] + next(40);
		let units = random16(&mut next, len);
		let chunks: Vec<usize> = (0..4).map(|_| 1 + next(5000)).collect();
		assert_eq!(lossy16(&units, &chunks), std_lossy16(&units), "round {round}");
		let cap = [4, 5, 7, 64, 100, 1 << 16][round % 6];
		let (text, error) = strict16(&units, &chunks, cap);
		let (want, unit) = std_strict16(&units);
		assert_eq!(text, want, "round {round}");
		assert_eq!(error, unit.map(u32::from), "round {round}");
	}
}

#[test]
fn lone_surrogate_at_every_simd_lane_is_found() {
	// Clean text with one defect at each position of the 32-unit steps,
	// including a pair cut by a step and a high surrogate last.
	for len in [31, 32, 33, 64, 65, 100] {
		for at in 0..len {
			for defect in [&[0xd800][..], &[0xdc00], &[0xd800, 0x41], &[0xd83e, 0xdd80]] {
				let mut units = vec![0x4e2d_u16; len];
				let end = (at + defect.len()).min(len);
				units[at..end].copy_from_slice(&defect[..end - at]);
				assert_eq!(lossy16(&units, &[len]), std_lossy16(&units), "{len} {at}");
				let (text, error) = strict16(&units, &[len], 1 << 12);
				let (want, unit) = std_strict16(&units);
				assert_eq!((text, error), (want, unit.map(u32::from)), "{len} {at}");
			}
		}
	}
}

#[test]
fn byte_swapped_input_encodes_like_native() {
	let mut next = rng(7);
	for len in [5, 40, 5000] {
		let units = random16(&mut next, len);
		let swapped: Vec<u16> = units.iter().map(|u| u.swap_bytes()).collect();
		let (be, le) = if cfg!(target_endian = "little") {
			(&swapped, &units)
		} else {
			(&units, &swapped)
		};
		let mut be_text = String::new();
		LossyEncoder::<Utf16Be, _>::new(|s| be_text.push_str(s)).feed(be);
		let mut le_text = String::new();
		LossyEncoder::<Utf16Le, _>::new(|s| le_text.push_str(s)).feed(le);
		assert_eq!(be_text, std_lossy16(&units));
		assert_eq!(le_text, be_text);
	}
}

#[test]
fn strict_errors_come_after_the_text_before_them() {
	let units = [0x61, 0x62, 0xdc00, 0x63];
	let mut encoder = Utf8Encoder::<Utf16>::new();
	let mut out = [0; 16];
	let mut input = &units[..];
	assert_eq!(encoder.encode(&mut input, &mut out), Ok("ab"));
	assert_eq!(input, &units[2..]);
	assert_eq!(encoder.encode(&mut input, &mut out).map_err(|e| e.unit()), Err(0xdc00));
	assert_eq!(encoder.encode(&mut input, &mut out), Ok("c"));
	assert_eq!(input, []);
}

#[test]
fn scalar_input_stops_before_the_first_char_that_does_not_fit() {
	let text = "AÀ中🦀𐀀🍓ü\0".repeat(21);
	let chars: Vec<_> = text.chars().collect();
	let mut out = vec![0; text.len()];
	for room in 0..=out.len() {
		let mut rest = chars.as_slice();
		let written = xutf::encode_chars(&mut rest, &mut out[..room]);
		assert_eq!(written, &text[..text.floor_char_boundary(room)]);
		assert_eq!(rest, &chars[written.chars().count()..]);
	}
}

#[test]
fn a_full_output_keeps_the_rest_and_pairs_intact() {
	let units: Vec<u16> = "a🦀中".encode_utf16().collect();
	let mut encoder = Utf8Encoder::<Utf16>::new();
	let mut input = &units[..];
	// The crab needs 4 bytes: 3 stop before it without reading its pair.
	let mut out = [0; 3];
	assert_eq!(encoder.encode(&mut input, &mut out), Ok("a"));
	assert_eq!(encoder.encode(&mut input, &mut out), Ok(""));
	assert_eq!(input.len(), 3);
	let mut out = [0; 4];
	assert_eq!(encoder.encode(&mut input, &mut out), Ok("🦀"));
	assert_eq!(encoder.encode_lossy(&mut input, &mut out), "中");
	assert!(!encoder.is_pending());
}

#[test]
fn pairs_cross_vector_and_output_boundaries_without_overwriting_the_buffer() {
	// The low surrogate in lane zero followed by 15 three-byte scalars
	// makes the longest first-half output of the AVX-512 block: 49 bytes.
	let text =
		format!("{}\u{10ffff}{}\0\u{10000}{}", "中".repeat(31), "中".repeat(15), "🦀éa".repeat(32));
	let units: Vec<_> = text.encode_utf16().collect();
	let mut storage = vec![0; text.len() + 1];
	for room in 0..=text.len() {
		storage.fill(0xa5);
		let mut input = units.as_slice();
		let piece = Utf8Encoder::<Utf16>::new()
			.encode(&mut input, &mut storage[..room])
			.unwrap();
		let end = text.floor_char_boundary(room);
		assert_eq!(piece, &text[..end], "room {room}");
		assert_eq!(input, &units[text[..end].encode_utf16().count()..]);
		assert!(storage[room..].iter().all(|&byte| byte == 0xa5), "store escaped {room} bytes");
	}
}

#[test]
fn a_pending_high_surrogate_is_one_error_at_the_end() {
	let mut text = String::new();
	let mut encoder = LossyEncoder::<Utf16, _>::new(|s| text.push_str(s));
	encoder.feed(&[0x61, 0xd83e]);
	encoder.feed(&[]);
	drop(encoder);
	assert_eq!(text, "a\u{fffd}");

	let mut encoder = Utf8Encoder::<Utf16>::new();
	let mut input = &[0xd83e][..];
	assert_eq!(encoder.encode(&mut input, &mut [0; 8]), Ok(""));
	assert_eq!(encoder.finish().map_err(|e| e.unit()), Err(0xd83e));
	assert_eq!(encoder.finish(), Ok(()));
}

#[test]
fn utf32_strict_rejects_invalid_scalars_inside_a_running_width_class() {
	for clean in [0x7fu32, 0x410, 0x4e2d, 0xe000, 0x1f642] {
		for bad in [0xd800, 0xdfff, 0x11_0000, u32::MAX] {
			for at in 16..48 {
				let mut units = [clean; 64];
				units[at] = bad;
				let mut input = units.as_slice();
				let mut encoder = Utf8Encoder::<Utf32>::new();
				let mut buf = [0; 256];
				let expected = char::from_u32(clean).unwrap().to_string().repeat(at);
				assert_eq!(encoder.encode(&mut input, &mut buf), Ok(expected.as_str()));
				assert_eq!(encoder.encode(&mut input, &mut buf).unwrap_err().unit(), bad);
				assert_eq!(input, &units[at + 1..]);
			}
		}
	}
}

#[test]
fn utf32_rejects_surrogates_and_values_past_the_last_scalar() {
	let mut next = rng(11);
	let edges = [0, 0x7f, 0x80, 0x7ff, 0x800, 0xd7ff, 0xd800, 0xdfff, 0xe000, 0xffff, 0x10000];
	let edges = [&edges[..], &[0x10_ffff, 0x11_0000, 0xffff_ffff, 0x1f980]].concat();
	for len in [3, 16, 17, 1000] {
		let units: Vec<u32> = (0..len).map(|_| edges[next(edges.len())]).collect();
		let want: String = units
			.iter()
			.map(|&u| char::from_u32(u).unwrap_or('\u{fffd}'))
			.collect();
		let mut text = String::new();
		LossyEncoder::<Utf32, _>::new(|s| text.push_str(s)).feed(&units);
		assert_eq!(text, want);

		let swapped: Vec<u32> = units.iter().map(|u| u.swap_bytes()).collect();
		let foreign = if cfg!(target_endian = "little") {
			&swapped
		} else {
			&units
		};
		let mut text = String::new();
		LossyEncoder::<Utf32Be, _>::new(|s| text.push_str(s)).feed(foreign);
		assert_eq!(text, want);

		let first = units.iter().position(|&u| char::from_u32(u).is_none());
		let want_strict = match first {
			Some(at) => (want.chars().take(at).collect(), Some(units[at])),
			None => (want, None),
		};
		let mut input = &units[..];
		let mut out = vec![0; 4 * len];
		let mut encoder = Utf8Encoder::<Utf32>::new();
		let mut text = String::new();
		let error = loop {
			if input.is_empty() {
				break None;
			}
			match encoder.encode(&mut input, &mut out) {
				Ok(piece) => text.push_str(piece),
				Err(e) => break Some(e.unit()),
			}
		};
		assert_eq!((text, error), want_strict);
	}
}
