//! Pure ranking kernel. Inputs are pre-tokenized ASCII. No tool arguments or authority.
//! Build in Runtime with rustc --crate-type cdylib -O native/tool_rank.rs -o native/tool_rank.dll
use std::slice;

/// # Safety
/// Caller provides two readable byte buffers and a distinct writable buffer of n doubles.
/// Each document occupies one line. The caller retains all buffers for the call.
#[no_mangle]
pub unsafe extern "C" fn youtab_bm25_v1(
    data: *const u8, size: usize, query: *const u8, length: usize,
    out: *mut f64, n: usize,
) -> i32 {
    if n == 0 || n > 4096 || size > 8388608 || length == 0 || length > 128 ||
        data.is_null() || query.is_null() || out.is_null() {
        return 0;
    }
    let bytes = unsafe { slice::from_raw_parts(data, size) };
    let terms = unsafe { slice::from_raw_parts(query, length) };
    let scores = unsafe { slice::from_raw_parts_mut(out, n) };
    let docs: Vec<_> = bytes.split(|&v| v == b'\n').collect();
    if docs.len() != n {
        return 0;
    }
    let sizes: Vec<_> = docs.iter().map(|d| {
        if d.is_empty() { 0 } else { 1 + d.iter().filter(|&&b| b == b' ').count() }
    }).collect();
    let avg = (sizes.iter().sum::<usize>() as f64 / n as f64).max(1.0);
    scores.fill(0.0);
    let mut counts = vec![0usize; n];
    for term in terms.split(|&b| b == b' ') {
        if term.is_empty() { return 0; }
        let mut df = 0usize;
        for (doc, count) in docs.iter().zip(counts.iter_mut()) {
            *count = doc.split(|&b| b == b' ').filter(|&word| word == term).count();
            df += usize::from(*count > 0);
        }
        let idf = (1.0 + ((n - df) as f64 + 0.5) / (df as f64 + 0.5)).ln();
        for ((score, &count), &len) in scores.iter_mut().zip(&counts).zip(&sizes) {
            let tf = count as f64;
            let norm = tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len as f64 / avg));
            *score += idf * norm;
        }
    }
    1
}
