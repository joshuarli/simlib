//! Digest algorithms implemented independently from public specifications.
//!
//! Digest bytes use big-endian presentation order (the conventional order for
//! SHA-256 and FNV-1a hexadecimal values); envelope numeric fields use
//! little-endian order.

use core::fmt::{self, Write as _};

/// A named digest algorithm recorded in an artifact envelope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DigestAlgorithm {
    /// 64-bit FNV-1a, the public Fowler-Noll-Vo specification.
    Fnv1a64,
    /// SHA-256 from FIPS 180-4.
    Sha256,
}

impl DigestAlgorithm {
    /// Stable identifier recorded in envelopes and reports.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::Fnv1a64 => "fnv1a64",
            Self::Sha256 => "sha256",
        }
    }

    /// Raw digest length in bytes.
    #[must_use]
    pub const fn digest_len(self) -> usize {
        match self {
            Self::Fnv1a64 => 8,
            Self::Sha256 => 32,
        }
    }

    pub(crate) const fn tag(self) -> u8 {
        match self {
            Self::Fnv1a64 => 1,
            Self::Sha256 => 2,
        }
    }

    pub(crate) const fn from_tag(tag: u8) -> Option<Self> {
        match tag {
            1 => Some(Self::Fnv1a64),
            2 => Some(Self::Sha256),
            _ => None,
        }
    }

    /// Hashes `data` with this algorithm.
    #[must_use]
    pub fn hash(self, data: &[u8]) -> Digest {
        self.hash_slices(&[data])
    }

    pub(crate) fn hash_slices(self, slices: &[&[u8]]) -> Digest {
        let bytes = match self {
            Self::Fnv1a64 => fnv1a64(slices).to_be_bytes().to_vec(),
            Self::Sha256 => {
                let mut hasher = Sha256::new();
                for slice in slices {
                    hasher.update(slice);
                }
                hasher.finalize().to_vec()
            }
        };
        Digest {
            algorithm: self,
            bytes,
        }
    }
}

/// A digest value tagged with the algorithm that produced it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Digest {
    algorithm: DigestAlgorithm,
    bytes: Vec<u8>,
}

impl Digest {
    pub(crate) fn from_raw(algorithm: DigestAlgorithm, bytes: &[u8]) -> Self {
        debug_assert_eq!(bytes.len(), algorithm.digest_len());
        Self {
            algorithm,
            bytes: bytes.to_vec(),
        }
    }

    /// Returns the algorithm that produced this digest.
    #[must_use]
    pub const fn algorithm(&self) -> DigestAlgorithm {
        self.algorithm
    }

    /// Returns the raw digest bytes.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Formats the digest as lowercase hexadecimal without an algorithm prefix.
    #[must_use]
    pub fn to_hex(&self) -> String {
        let mut out = String::with_capacity(self.bytes.len() * 2);
        for &byte in &self.bytes {
            let _ = write!(out, "{byte:02x}");
        }
        out
    }

    /// Recomputes the digest of `data` and compares it with this value.
    #[must_use]
    pub fn matches(&self, data: &[u8]) -> bool {
        self.algorithm.hash(data) == *self
    }
}

impl fmt::Display for Digest {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.algorithm.id(), self.to_hex())
    }
}

fn fnv1a64(slices: &[&[u8]]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for slice in slices {
        for &byte in *slice {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(PRIME);
        }
    }
    hash
}

#[derive(Debug, Clone)]
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    total_len: u64,
}

impl Sha256 {
    const INITIAL_STATE: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];

    const ROUND_CONSTANTS: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];

    const fn new() -> Self {
        Self {
            state: Self::INITIAL_STATE,
            buffer: [0u8; 64],
            buffer_len: 0,
            total_len: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_len = self.total_len.wrapping_add(data.len() as u64);
        if self.buffer_len > 0 {
            let take = (64 - self.buffer_len).min(data.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&data[..take]);
            self.buffer_len += take;
            data = &data[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buffer[..data.len()].copy_from_slice(data);
            self.buffer_len = data.len();
        }
    }

    fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_len.wrapping_mul(8);
        let pad_len = if self.buffer_len < 56 {
            56 - self.buffer_len
        } else {
            120 - self.buffer_len
        };
        let mut padding = [0u8; 64];
        padding[0] = 0x80;
        self.update(&padding[..pad_len]);
        self.update(&bit_len.to_be_bytes());
        debug_assert_eq!(self.buffer_len, 0);
        let mut out = [0u8; 32];
        let (chunks, _) = out.as_chunks_mut::<4>();
        for (chunk, word) in chunks.iter_mut().zip(self.state) {
            *chunk = word.to_be_bytes();
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut schedule = [0u32; 64];
        let (block_words, _) = block.as_chunks::<4>();
        for (slot, chunk) in schedule.iter_mut().take(16).zip(block_words) {
            *slot = u32::from_be_bytes(*chunk);
        }
        for i in 16..64 {
            let w15 = schedule[i - 15];
            let w2 = schedule[i - 2];
            let s0 = w15.rotate_right(7) ^ w15.rotate_right(18) ^ (w15 >> 3);
            let s1 = w2.rotate_right(17) ^ w2.rotate_right(19) ^ (w2 >> 10);
            schedule[i] = schedule[i - 16]
                .wrapping_add(s0)
                .wrapping_add(schedule[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for (&k, &w) in Self::ROUND_CONSTANTS.iter().zip(schedule.iter()) {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choice = (e & f) ^ (!e & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(choice)
                .wrapping_add(k)
                .wrapping_add(w);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        let working = [a, b, c, d, e, f, g, h];
        for (slot, value) in self.state.iter_mut().zip(working) {
            *slot = slot.wrapping_add(value);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fnv1a64_reference_vectors() {
        let cases = [
            ("", "cbf29ce484222325"),
            ("a", "af63dc4c8601ec8c"),
            ("foobar", "85944171f73967e8"),
            ("hello world", "779a65e7023cd2e7"),
        ];
        for (input, expected) in cases {
            let digest = DigestAlgorithm::Fnv1a64.hash(input.as_bytes());
            assert_eq!(digest.to_hex(), expected, "input {input:?}");
            assert_eq!(digest.to_string(), format!("fnv1a64:{expected}"));
            assert!(digest.matches(input.as_bytes()));
        }
    }

    #[test]
    fn sha256_reference_vectors() {
        let cases = [
            (
                "",
                "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            ),
            (
                "abc",
                "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
            ),
            (
                "abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
        ];
        for (input, expected) in cases {
            let digest = DigestAlgorithm::Sha256.hash(input.as_bytes());
            assert_eq!(digest.to_hex(), expected, "input {input:?}");
            assert_eq!(digest.to_string(), format!("sha256:{expected}"));
            assert!(digest.matches(input.as_bytes()));
        }
    }

    #[test]
    fn sha256_million_a_vector() {
        let data = vec![b'a'; 1_000_000];
        let digest = DigestAlgorithm::Sha256.hash(&data);
        assert_eq!(
            digest.to_hex(),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    #[test]
    fn streaming_update_matches_one_shot() {
        let data: Vec<u8> = (0u8..=255).cycle().take(200).collect();
        let one_shot = DigestAlgorithm::Sha256.hash(&data);
        let mut hasher = Sha256::new();
        for chunk in data.chunks(7) {
            hasher.update(chunk);
        }
        let split = hasher.finalize();
        assert_eq!(one_shot.as_bytes(), split);
    }
}
