fn prmt(first: u32, second: u32, selector: u32) -> u32 {
    let bytes = u64::from(first) | (u64::from(second) << 32);
    (0..4).fold(0, |result, offset| {
        let selected = (selector >> (4 * offset)) & 7;
        result | ((((bytes >> (selected * 8)) & 0xff) as u32) << (8 * offset))
    })
}

#[test]
fn keep_all_binary_half2_bits() {
    let source = include_str!("region_snn_device.cuh");
    assert!(source.contains("0x7531") && source.contains("0x1404 : 0x3424"));

    for pattern in 0..16 {
        let word = |pair| {
            let first = if pattern & (1 << (2 * pair)) != 0 { 0x3c00 } else { 0 };
            let second = if pattern & (1 << (2 * pair + 1)) != 0 { 0x3c00 } else { 0 };
            first | (second << 16)
        };
        let packed = prmt(word(0), word(1), 0x7531);
        assert_eq!(prmt(packed, 0, 0x1404), word(0));
        assert_eq!(prmt(packed, 0, 0x3424), word(1));
    }
}
