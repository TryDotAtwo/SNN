const ONE: u16 = 0x3c00;
const EXPONENT: u16 = 0x7c00;
const SIGN: u16 = 0x8000;
const MANTISSA: u16 = 0x03ff;

fn is_spike(value: u16) -> bool {
    let is_nan = (value & EXPONENT) == EXPONENT && (value & MANTISSA) != 0;
    value & SIGN == 0 && !is_nan && value >= ONE
}

fn nonzero_words(value: u32) -> u32 {
    u32::from(if value as u16 != 0 { u16::MAX } else { 0 })
        | (u32::from(if value >> 16 != 0 { u16::MAX } else { 0 }) << 16)
}

fn encode(reset: u32, spike: u32) -> u32 {
    let special = reset & nonzero_words(spike);
    let payload = (special & 0x03ff03ff) | ((special & 0x80008000) >> 5);
    let special_words = nonzero_words(special);
    ((reset | spike) & !special_words) | ((0x40004000 | payload) & special_words)
}

fn decode(state: u32) -> (u32, u32) {
    let spike =
        (if is_spike(state as u16) { u32::from(ONE) } else { 0 }) |
        (if is_spike((state >> 16) as u16) { u32::from(ONE) << 16 } else { 0 });
    let fired = nonzero_words(spike);
    let special = (state ^ 0x3c003c00) & fired;
    let payload = (state & 0x03ff03ff) | ((state & 0x04000400) << 5);
    ((state & !fired) | ((0x7c007c00 | payload) & nonzero_words(special)), spike)
}

#[test]
fn recover_previous_voltage_and_spike_independently_per_half() {
    for value in 0u16..=u16::MAX {
        if !is_spike(value) {
            let state = u32::from(value);
            assert_eq!(decode(encode(state, u32::from(ONE) << 16)), (state, u32::from(ONE) << 16));
            let state = u32::from(value) << 16;
            assert_eq!(decode(encode(state, u32::from(ONE))), (state, u32::from(ONE)));
        }
        let is_nan = (value & EXPONENT) == EXPONENT && (value & MANTISSA) != 0;
        if is_nan {
            let state = u32::from(value) | (u32::from(value ^ SIGN) << 16);
            let spikes = 0x3c003c00;
            assert_eq!(decode(encode(state, spikes)), (state, spikes));
            assert_eq!(decode(encode(state, u32::from(ONE))), (state, u32::from(ONE)));
        }
    }
}
