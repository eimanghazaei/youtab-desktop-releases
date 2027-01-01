//! Read screenshot metadata without allocating or decoding the full frame.
//! Standard padded base64 only. Unknown formats fall back to the host decoder.
fn digit(b: u8) -> Option<u8> {
    match b {
        b'A'..=b'Z' => Some(b - b'A'),
        b'a'..=b'z' => Some(b - b'a' + 26),
        b'0'..=b'9' => Some(b - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    }
}

fn dimensions(data: &[u8]) -> Option<(u32, u32)> {
    if data.len() < 32 || data.len() % 4 != 0 { return None; }
    let padding = if data.ends_with(b"==") { 2 } else { usize::from(data.ends_with(b"=")) };
    let len = data.len() / 4 * 3 - padding;
    if data[..data.len() - padding].iter().any(|&b| digit(b).is_none()) { return None; }
    let byte = |i: usize| -> Option<u8> {
        if i >= len { return None; }
        let offset = i / 3 * 4 + i % 3;
        let shift = 2 + (i % 3) * 2;
        Some((digit(data[offset])? << shift) | (digit(data[offset + 1])? >> (6 - shift)))
    };
    let word = |i| Some(u16::from_be_bytes([byte(i)?, byte(i + 1)?]) as u32);
    if data.starts_with(b"iVBORw0KGgo") && len >= 24 {
        let dword = |i| Some((word(i)? << 16) | word(i + 2)?);
        return Some((dword(16)?, dword(20)?));
    }
    if word(0)? != 0xffd8 { return None; }
    let mut i = 2;
    // Jump over JPEG metadata, bounding work even for malformed marker streams.
    for _ in 0..1024 {
        if byte(i)? != 0xff { return None; }
        let marker = byte(i + 1)?;
        i += 2;
        if marker == 0xff { i -= 1; continue; }
        if marker == 0xda || marker == 0xd9 { return None; }
        if matches!(marker, 0xd0..=0xd8) { continue; }
        let size = word(i)? as usize;
        if size < 2 || size > len - i { return None; }
        if matches!(marker, 0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf) {
            if size < 7 { return None; }
            return Some((word(i + 5)?, word(i + 3)?));
        }
        i += size;
    }
    None
}

/// # Safety
/// Caller keeps a readable buffer of len bytes alive for this synchronous call.
#[no_mangle]
pub unsafe extern "C" fn youtab_capture_dimensions_v1(ptr: *const u8, len: usize) -> u64 {
    if ptr.is_null() || len > isize::MAX as usize { return 0; }
    match dimensions(unsafe { std::slice::from_raw_parts(ptr, len) }) {
        Some((w, h)) if w > 0 && h > 0 => (w as u64) << 32 | h as u64,
        _ => 0,
    }
}
