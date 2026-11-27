//! Permissive UTF-8 / UTF-16 / UTF-32 transcoding, comparison and BOM
//! detection, with SIMD ASCII fast paths.
//!
//! A Rust port of the `xstd::codepoint_cvt` / `utf_*` family. Design points
//! carried over:
//!
//! - **Permissive, non-validating codecs.** Decoding never fails: truncated
//!   UTF-8 sequences decode to `0` (consuming the remainder), lone surrogates
//!   pass through, garbage-in produces garbage-out. Values are raw `u32`
//!   codepoints, not `char`.
//! - **ASCII-only case folding** for the `*_ignore_ascii_case` operations and
//!   [`AsciiCase`] transcoding.
//! - **Foreign endianness** as a type parameter: [`Utf16<true>`](Utf16) is
//!   byte-swapped relative to the native byte order (see [`Utf16Be`] /
//!   [`Utf16Le`] aliases).
//! - **Terminal text primitives**, allocation-free and generic over the
//!   encoding: grapheme segmentation ([`graphemes`], UAX #29 incl. `GB9c` and
//!   GB11) with double-ended, exact-length iterators, visible cell width
//!   ([`width`]), width truncation ([`truncate`]), greedy word wrap ([`wrap`]),
//!   and SIMD ANSI/VT stripping in place ([`MakeAnsiStripped`],
//!   [`IntoAnsiStripped`]). The [`Text`] extension trait exposes them as
//!   methods on `str` and native code-unit slices. Unicode properties come from
//!   the generated [`UNICODE_VERSION`] trie (`scripts/gen_props.py`).
//! - **Scalar property lookups**: NFC/NFD/NFKC/NFKD normalization with a SIMD
//!   quick-check ([`ToUnicodeNormalized`], [`is_nfc`], [`is_nfkc`]), plus
//!   permissive `General_Category` ([`general_category`],
//!   [`general_category_group`]) and UAX #24 script ([`script`]) — the lookup
//!   surface of the `unicode-normalization`, `unicode-properties` and
//!   `unicode-script` crates from one table family, also as [`Ucd`] methods on
//!   `char`/`u32`.
//! - **Scanners over 64-unit SIMD blocks**: line splitting with
//!   [`LineEnds::Lf`], universal, or Python's Unicode line ends ([`lines`],
//!   [`lines_str`], [`Text::split_lines`]); byte-class search, counting,
//!   trimming and field splitting over up to eight ranges ([`UnitSet`]); and
//!   substring search, also ASCII-caseless ([`find`], [`rfind`], [`find_iter`],
//!   [`find_ignore_ascii_case`]).
//! - **Validation of byte streams cut anywhere**: [`valid_prefix`] (the valid
//!   part [`core::str::from_utf8`] reports, 64 bytes at a time with SIMD),
//!   [`valid_text_prefix`] (stopping at C0 controls and DEL as well),
//!   [`Utf8Decoder`] for the bytes they leave, and the terminal printing fast
//!   paths [`plain_prefix`] and [`wide_run`].
//! - **Incremental, zero-copy decoding with error handling**: the `utf-8`
//!   crate's API on the SIMD validator — [`decode`] splits a buffer at its
//!   first malformed or cut-off sequence ([`DecodeError`], [`Incomplete`]),
//!   [`LossyDecoder`] pushes the `&str` pieces of chunked input to a callback
//!   and [`BufReadDecoder`] pulls them from a [`std::io::BufRead`].
//! - **Incremental encoding into UTF-8**, the other direction: [`Utf8Encoder`]
//!   encodes UTF-16 or UTF-32 cut anywhere (surrogate pairs included) into a
//!   caller's buffer, strictly ([`EncodeError`]) or with U+FFFD for lone
//!   surrogates, and [`LossyEncoder`] pushes the `&str` pieces to a callback.
//! - **Strict stream decoding** from any [`std::io::BufRead`]
//!   ([`BufReadCharsExt`]): batch-decoded `char` iteration in every supported
//!   encoding, with errors that carry the offending bytes ([`ReadCharError`]).
//!   Drop-in compatible with (and considerably faster than) the `utf8-chars`
//!   crate.
//! - **Method-level entry points** for the codec itself: [`Text::transcode`]
//!   infers the target encoding from the container it fills ([`TextBuf`]),
//!   [`Text::unit_offset`] maps a char or UTF-16 index back to an offset
//!   ([`unit_offset`], the inverse of [`transcoded_len`]), [`Text::eq_text`]
//!   compares across encodings, and [`Encoding::from_bytes`] decodes a
//!   BOM-tagged byte stream into that encoding's
//!   [`Container`](Encoding::Container).
//!
//! Special-op mapping from the C++ original:
//!
//! | C++ (`xstd`)                          | Rust                                        |
//! |---------------------------------------|---------------------------------------------|
//! | clang vector extensions (`xvec`)      | `core::simd` (LLVM vector IR)               |
//! | `bit_pdep` / `bit_pext` (BMI2)        | `_pdep_u32` / `_pext_u32` under `cfg(bmi2)`  |
//! | `assume(..)`                          | `core::hint::assert_unchecked`              |
//! | `bswapw` / `bswapd`                   | `u16::swap_bytes` / `u32::swap_bytes`       |
//! | `lsb(mask())`                         | `Mask::to_bitmask().trailing_zeros()`       |
//! | overlapped tail vector load/store     | `Simd::from_slice` / `copy_to_slice` on an  |
//! |                                       | overlapping window at `limit - N`           |
//!
//! Deliberate fixes over the original:
//! - UTF-16 encode computes the low surrogate as `0xDC00 | (cp & 0x3FF)`; the
//!   C++ `0xDC00 | uint16_t(cp)` corrupts pairs when bit 13 of `cp - 0x10000`
//!   is set (e.g. U+12000).
//! - `compare` orders by decoded codepoint everywhere (the C++ mixed UTF-16
//!   code-unit order with codepoint order) and a longer string with a trailing
//!   `NUL` codepoint no longer compares equal to its prefix.

#![feature(portable_simd)]
#![feature(stmt_expr_attributes)]

extern crate alloc;

mod bytes;
mod compare;
mod convert;
mod decode;
mod encode;
mod encoding;
mod find;
mod grapheme;
mod kernel;
mod lines;
mod native;
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
mod neon_encode;
mod normalize;
mod offset;
mod props;
#[cfg(test)]
mod props_tests;
mod read;
mod set;
mod simd;
mod strip;
mod tables;
mod text;
mod truncate;
mod ucd;
#[cfg(test)]
mod ucd_tests;
mod unit;
mod utf16;
mod utf32;
mod utf8;
mod valid;
mod width;
mod wrap;
#[cfg(target_arch = "x86_64")]
mod x86;

pub use bytes::{Bom, detect_bom, from_bytes};
pub use compare::{compare, compare_ignore_ascii_case, equals, equals_ignore_ascii_case};
pub use convert::{
	AsciiCase, TextBuf, to_string, transcode, transcode_into, transcode_with_case, transcoded_len,
};
pub use decode::{
	BufReadDecoder, BufReadDecoderError, DecodeError, Incomplete, LossyDecoder,
	REPLACEMENT_CHARACTER, decode,
};
pub use encode::{EncodeError, LossyEncoder, StreamEncode, Utf8Encoder, encode_chars};
pub use encoding::{Codepoints, Encoding, Kind, chars, codepoints};
pub use find::{
	FindIter, find, find_ignore_ascii_case, find_ignore_ascii_case_str, find_iter,
	find_iter_ignore_ascii_case, rfind, rfind_ignore_ascii_case, rfind_ignore_ascii_case_str,
};
pub use grapheme::{
	Cluster, Grapheme, GraphemeIndices, Graphemes, StrGraphemeIndices, StrGraphemes,
	grapheme_indices, grapheme_indices_str, graphemes, graphemes_str,
};
pub use lines::{Line, LineEnds, Lines, StrLines, lines, lines_str};
pub use normalize::{
	IntoUnicodeNormalized, MakeUnicodeNormalized, NormalizationError, ToUnicodeNormalized,
	canonical_combining_class, is_nfc, is_nfc_codepoints, is_nfkc, is_nfkc_codepoints,
};
pub use offset::unit_offset;
pub use props::UNICODE_VERSION;
pub use read::{BufReadCharsExt, Chars, CharsRaw, ReadCharError, StreamDecode};
pub use set::{Fields, StrFields, UnitSet};
pub use simd::plain_prefix;
pub use strip::{IntoAnsiStripped, MakeAnsiStripped, ToAnsiStripped, width_ansi, width_ansi_str};
pub use text::Text;
pub use truncate::{
	skip_columns, skip_columns_str, truncate, truncate_measured, truncate_measured_str, truncate_str,
};
pub use ucd::{
	GeneralCategory, GeneralCategoryGroup, Script, UCD_VERSION, Ucd, general_category,
	general_category_group, script,
};
pub use unit::Unit;
pub use utf8::Utf8;
pub use utf16::Utf16;
pub use utf32::Utf32;
pub use valid::{Utf8Decoder, Utf8Step, valid_prefix, valid_text_prefix};
pub use width::{
	WIDE_RUN, is_emoji_presentation_base, simple_width, wide_run, width, width_char, width_str,
	width_within, width_within_str,
};
pub use wrap::{
	StrWrapped, Wrapped, WrappedLine, WrappedMeasured, wrap, wrap_measured, wrap_measured_str,
	wrap_str,
};

/// Little-endian UTF-16, regardless of the native byte order.
#[cfg(target_endian = "little")]
pub type Utf16Le = Utf16<false>;
/// Big-endian UTF-16, regardless of the native byte order.
#[cfg(target_endian = "little")]
pub type Utf16Be = Utf16<true>;
/// Little-endian UTF-32, regardless of the native byte order.
#[cfg(target_endian = "little")]
pub type Utf32Le = Utf32<false>;
/// Big-endian UTF-32, regardless of the native byte order.
#[cfg(target_endian = "little")]
pub type Utf32Be = Utf32<true>;

#[cfg(target_endian = "big")]
pub type Utf16Le = Utf16<true>;
#[cfg(target_endian = "big")]
pub type Utf16Be = Utf16<false>;
#[cfg(target_endian = "big")]
pub type Utf32Le = Utf32<true>;
#[cfg(target_endian = "big")]
pub type Utf32Be = Utf32<false>;
