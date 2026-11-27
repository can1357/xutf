//! `AArch64` NEON prefix conversion for UTF-16 to UTF-8.

use core::arch::aarch64::*;

/// Narrows 64 ASCII units with one horizontal test for the whole block.
#[inline(always)]
unsafe fn narrow_ascii64(src: *const u16, dst: *mut u8) -> bool {
	// SAFETY: caller provides 64 units of source and 64 bytes of destination.
	unsafe {
		let a = vld1q_u16(src);
		let b = vld1q_u16(src.add(8));
		let c = vld1q_u16(src.add(16));
		let d = vld1q_u16(src.add(24));
		let e = vld1q_u16(src.add(32));
		let f = vld1q_u16(src.add(40));
		let g = vld1q_u16(src.add(48));
		let h = vld1q_u16(src.add(56));
		let bits = vorrq_u16(
			vorrq_u16(vorrq_u16(a, b), vorrq_u16(c, d)),
			vorrq_u16(vorrq_u16(e, f), vorrq_u16(g, h)),
		);
		if vmaxvq_u16(bits) >= 0x80 {
			return false;
		}
		let narrow = |a, b| vuzp1q_u8(vreinterpretq_u8_u16(a), vreinterpretq_u8_u16(b));
		vst1q_u8(dst, narrow(a, b));
		vst1q_u8(dst.add(16), narrow(c, d));
		vst1q_u8(dst.add(32), narrow(e, f));
		vst1q_u8(dst.add(48), narrow(g, h));
		true
	}
}

/// Compacts sixteen one/two-byte lanes from their lead/trailing byte planes.
#[inline(always)]
unsafe fn short16(first: uint8x16_t, tail: uint8x16_t, ascii: uint8x16_t, dst: *mut u8) -> usize {
	// SAFETY: the caller provides 32 writable bytes. Each mask byte selects
	// one of the 256 packing rows; each shuffle leaves the source in registers.
	unsafe {
		let bits = vandq_u8(
			ascii,
			vld1q_u8([1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr()),
		);
		let bits = vpaddq_u8(bits, bits);
		let bits = vpaddq_u8(bits, bits);
		let bits = vpaddq_u8(bits, bits);
		let [low, high] = vgetq_lane_u16::<0>(vreinterpretq_u16_u8(bits)).to_le_bytes();
		let a = &crate::tables::UTF16_ONE_TWO[usize::from(low)];
		let b = &crate::tables::UTF16_ONE_TWO[usize::from(high)];
		vst1q_u8(dst, vqtbl1q_u8(vzip1q_u8(first, tail), vld1q_u8(a.shuffle.as_ptr())));
		vst1q_u8(
			dst.add(usize::from(a.written)),
			vqtbl1q_u8(vzip2q_u8(first, tail), vld1q_u8(b.shuffle.as_ptr())),
		);
		usize::from(a.written) + usize::from(b.written)
	}
}

/// Compacts four groups of four input lanes, using the generic layout
/// `[ascii, tail, three-byte lead, two-byte lead / middle byte]`.
#[inline(always)]
unsafe fn mixed16(
	lo: uint8x16_t,
	tail: uint8x16_t,
	lead3: uint8x16_t,
	head: uint8x16_t,
	ascii: uint8x16_t,
	one_two: uint8x16_t,
	dst: *mut u8,
) -> usize {
	// SAFETY: the caller provides the 52 bytes needed for overlapping stores.
	unsafe {
		// Fold two width flags per lane into one table index per four lanes.
		let weight = vld1q_u8([1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64, 1, 4, 16, 64].as_ptr());
		let bits = vorrq_u8(vandq_u8(ascii, weight), vandq_u8(one_two, vshlq_n_u8::<1>(weight)));
		let bits = vpaddq_u8(bits, bits);
		let bits = vpaddq_u8(bits, bits);
		let mask = vgetq_lane_u32::<0>(vreinterpretq_u32_u8(bits));
		let at = vreinterpretq_u16_u8(vzip1q_u8(lo, tail));
		let bt = vreinterpretq_u16_u8(vzip2q_u8(lo, tail));
		let ah = vreinterpretq_u16_u8(vzip1q_u8(lead3, head));
		let bh = vreinterpretq_u16_u8(vzip2q_u8(lead3, head));
		let chunks = [vzip1q_u16(at, ah), vzip2q_u16(at, ah), vzip1q_u16(bt, bh), vzip2q_u16(bt, bh)];
		let mut n = 0;
		for (chunk, m) in chunks.into_iter().zip(mask.to_le_bytes()) {
			let row = &crate::tables::UTF8_ONE_TWO_THREE_PACK[usize::from(m)];
			vst1q_u8(
				dst.add(n),
				vqtbl1q_u8(vreinterpretq_u8_u16(chunk), vld1q_u8(row.shuffle.as_ptr())),
			);
			n += usize::from(row.written);
		}
		n
	}
}

/// Encodes mixed BMP lanes, optionally interspersed with surrogates.
/// A pair contributes two bytes from each unit. `partners` holds the
/// high/low masks and the preceding unit's low byte in every lane.
#[inline(always)]
unsafe fn pack16(
	lo: uint8x16_t,
	hi: uint8x16_t,
	partners: Option<(uint8x16_t, uint8x16_t, uint8x16_t)>,
	dst: *mut u8,
) -> usize {
	// SAFETY: the caller validates the pairs and reserves 52 writable bytes.
	unsafe {
		let ascii = vceqq_u8(vorrq_u8(hi, vshrq_n_u8::<7>(lo)), vdupq_n_u8(0));
		let short = vcltq_u8(hi, vdupq_n_u8(8));
		let mut one_two = short;
		let head_bits = vsriq_n_u8::<6>(vshlq_n_u8::<2>(hi), lo);
		let mut head = vorrq_u8(
			vdupq_n_u8(0x80),
			vorrq_u8(vandq_u8(head_bits, vdupq_n_u8(0x3f)), vandq_u8(short, vdupq_n_u8(0x40))),
		);
		let mut tail = vorrq_u8(vdupq_n_u8(0x80), vandq_u8(lo, vdupq_n_u8(0x3f)));
		if let Some((high, low, prev)) = partners {
			one_two = vorrq_u8(short, vorrq_u8(high, low));
			// Adding U+10000 to the decoded scalar is adding 0x40 to
			// the high surrogate's ten payload bits. Propagate that carry
			// to its top byte when its low byte is >= 0xc0.
			let top = vsubq_u8(vsubq_u8(hi, vdupq_n_u8(0xd8)), vcgeq_u8(lo, vdupq_n_u8(0xc0)));
			let h1 = vorrq_u8(top, vdupq_n_u8(0xf0));
			let h2 = vorrq_u8(vshrq_n_u8::<2>(vaddq_u8(lo, vdupq_n_u8(0x40))), vdupq_n_u8(0x80));
			let l1 = vorrq_u8(
				vorrq_u8(
					vandq_u8(head_bits, vdupq_n_u8(0xf)),
					vandq_u8(vshlq_n_u8::<4>(prev), vdupq_n_u8(0x30)),
				),
				vdupq_n_u8(0x80),
			);
			head = vbslq_u8(high, h1, vbslq_u8(low, l1, head));
			tail = vbslq_u8(high, h2, tail);
		}
		if partners.is_some() && vminvq_u8(one_two) != 0 {
			return short16(vbslq_u8(ascii, lo, head), tail, ascii, dst);
		}
		let lead3 = vorrq_u8(vdupq_n_u8(0xe0), vshrq_n_u8::<4>(hi));
		if partners.is_some() && vmaxvq_u8(one_two) == 0 {
			vst3q_u8(dst, uint8x16x3_t(lead3, head, tail));
			return 48;
		}
		mixed16(lo, tail, lead3, head, ascii, one_two, dst)
	}
}

/// Encodes lanes known to be below the surrogate range. The high byte
/// classifies all sixteen at once; fixed-width runs bypass table packing.
#[inline(always)]
unsafe fn bmp16(lo: uint8x16_t, hi: uint8x16_t, max: u8, dst: *mut u8) -> usize {
	// SAFETY: the caller reserves 52 bytes (the largest mixed scratch store).
	unsafe {
		let shifted = vsriq_n_u8::<6>(vshlq_n_u8::<2>(hi), lo);
		let tail = vorrq_u8(vdupq_n_u8(0x80), vandq_u8(lo, vdupq_n_u8(0x3f)));
		if max < 8 {
			let ascii = vceqq_u8(vorrq_u8(hi, vshrq_n_u8::<7>(lo)), vdupq_n_u8(0));
			if vminvq_u8(ascii) != 0 {
				vst1q_u8(dst, lo);
				return 16;
			}
			let head = vorrq_u8(vdupq_n_u8(0xc0), shifted);
			return short16(vbslq_u8(ascii, lo, head), tail, ascii, dst);
		}
		if vminvq_u8(hi) >= 8 {
			let lead = vorrq_u8(vdupq_n_u8(0xe0), vshrq_n_u8::<4>(hi));
			let mid = vorrq_u8(vdupq_n_u8(0x80), vandq_u8(shifted, vdupq_n_u8(0x3f)));
			vst3q_u8(dst, uint8x16x3_t(lead, mid, tail));
			return 48;
		}
		pack16(lo, hi, None, dst)
	}
}

/// Streams wide ASCII blocks or a mix of BMP characters and surrogate pairs.
/// Unsupported input remains unread for the caller's exact scalar fallback.
#[inline]
pub fn utf16_to_utf8_prefix(src: &[u16], dst: &mut [u8]) -> (usize, usize) {
	let mut i = 0;
	let mut o;
	// SAFETY: the wide loop checks both ranges. The mixed loop loads 16
	// units, and its last possible scratch store ends at 3 * 12 + 16 bytes.
	unsafe {
		let s = src.as_ptr();
		let d = dst.as_mut_ptr();
		let ascii_end = src.len().min(dst.len());
		while ascii_end - i >= 64 && narrow_ascii64(s.add(i), d.add(i)) {
			i += 64;
		}
		o = i;
		let mut prev_lo = vdupq_n_u8(0);
		let mut prev_high = vdupq_n_u8(0);
		while src.len() - i >= 16 && dst.len() - o >= 52 {
			let ab = vld2q_u8(s.add(i).cast());
			let max = vmaxvq_u8(ab.1);
			if max < 0xd8 {
				if vgetq_lane_u8::<15>(prev_high) != 0 {
					break;
				}
				o += bmp16(ab.0, ab.1, max, d.add(o));
				prev_high = vdupq_n_u8(0);
			} else {
				let kind = vshrq_n_u8::<2>(ab.1);
				let high = vceqq_u8(kind, vdupq_n_u8(0x36));
				let low = vceqq_u8(kind, vdupq_n_u8(0x37));
				// A low must be preceded by a high, and a high must be
				// followed by a low, even across a 16-unit boundary.
				if vmaxvq_u8(veorq_u8(low, vextq_u8::<15>(prev_high, high))) != 0 {
					break;
				}
				let preceding_lo = vextq_u8::<15>(prev_lo, ab.0);
				o += pack16(ab.0, ab.1, Some((high, low, preceding_lo)), d.add(o));
				prev_high = high;
			}
			i += 16;
			prev_lo = ab.0;
		}
		// The loop admits a high half in the last lane and validates its low
		// partner at the next iteration. Never publish that half on exit.
		if vgetq_lane_u8::<15>(prev_high) != 0 {
			i -= 1;
			o -= 2;
		}
	}
	(i, o)
}
