//! Synthetic reference vectors for the consumer RNG adapters.
//!
//! The adapters reproduce two frozen legacy SplitMix64 stream conventions.
//! Consumers own their format version tags, domain namespaces and stream IDs;
//! these tests supply neutral synthesized version tags and raw stream IDs.
//! Expected values were computed with an independently authored Python
//! reference implementation of the same public SplitMix64 algorithm and
//! sampling conventions.

use sim_core::rng::{LemireStreamRng, ModuloStreamRng, StreamScheme};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;
const RESTORE_OFFSETS: [u64; 8] = [0, 1, 2, 7, 13, 101, 1_000, 9_999];

fn fnv1a64(mut hash: u64, bytes: &[u8]) -> u64 {
    for &byte in bytes {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(FNV_PRIME);
    }
    hash
}

fn digest_u64(values: &[u64]) -> u64 {
    let mut hash = FNV_OFFSET;
    for &value in values {
        hash = fnv1a64(hash, &value.to_le_bytes());
    }
    hash
}

// Independently computed synthetic adapter vectors (SIM-01).
// Neutral synthesized version tags; no consumer constants are embedded.

const SYNTH_A_VERSION: u64 = 0x5354_5245_414d_0001;
const SYNTH_B_VERSION: u64 = 0x4144_4150_5445_0002;

struct SeedCase {
    seed: u64,
    state: u64,
    first: u64,
    digest16: u64,
}

const SEED_CASES_A: [SeedCase; 8] = [
    SeedCase {
        seed: 0x0000_0000_0000_0000,
        state: 0x8d80_d8fb_8571_313f,
        first: 0x5620_4327_4085_9f5e,
        digest16: 0x600a_5588_d018_703f,
    },
    SeedCase {
        seed: 0x0000_0000_0000_0001,
        state: 0x5b07_03eb_3700_aa75,
        first: 0x1fac_4fc7_eb65_7d20,
        digest16: 0x622e_7c11_6bdc_a9a0,
    },
    SeedCase {
        seed: 0x0000_0000_0000_002a,
        state: 0x5ed7_40d8_167e_d24e,
        first: 0xc4ac_1359_1cfc_d9d0,
        digest16: 0x1ea8_f2ee_576a_e7c0,
    },
    SeedCase {
        seed: 0x0000_0000_0000_0063,
        state: 0x677b_b462_1b6b_9314,
        first: 0x2892_a3d2_2605_1166,
        digest16: 0xd535_c1e0_1e2e_2c05,
    },
    SeedCase {
        seed: 0x0123_4567_89ab_cdef,
        state: 0x550e_019a_ba45_b36a,
        first: 0xf4ce_258a_c6e9_3a05,
        digest16: 0x8354_6317_1157_3525,
    },
    SeedCase {
        seed: 0xdead_beef_1234_5678,
        state: 0x3375_a88f_4123_86fe,
        first: 0xa6f1_0866_81cc_b6e7,
        digest16: 0x399d_9aa6_89ad_f909,
    },
    SeedCase {
        seed: 0xffff_ffff_ffff_ffff,
        state: 0xc970_9df0_ed55_6b4b,
        first: 0xc2c4_4f56_f7e1_ec95,
        digest16: 0xfc81_d69d_3f2b_e7fb,
    },
    SeedCase {
        seed: 0x0000_0000_0000_07ea,
        state: 0x703c_c71b_6df7_6fde,
        first: 0xd880_ae8a_e19d_87c9,
        digest16: 0x46e0_26ac_7f03_9b18,
    },
];

const SEED_CASES_B: [SeedCase; 8] = [
    SeedCase {
        seed: 0x0000_0000_0000_0000,
        state: 0xa23f_7a29_7c09_8ff7,
        first: 0x5c10_3520_8a74_639f,
        digest16: 0x032b_c7a3_f5ea_b8fe,
    },
    SeedCase {
        seed: 0x0000_0000_0000_0001,
        state: 0xa07a_abd6_ade9_b936,
        first: 0x57dc_5ce6_1bba_53d9,
        digest16: 0xfd92_4746_9275_82cf,
    },
    SeedCase {
        seed: 0x0000_0000_0000_002a,
        state: 0xb436_4348_7a14_2e17,
        first: 0x1ca6_463f_34d7_4c17,
        digest16: 0x0c34_f283_bf21_9f63,
    },
    SeedCase {
        seed: 0x0000_0000_0000_0063,
        state: 0x9f63_a390_0392_8752,
        first: 0xd01a_5cd1_073a_6922,
        digest16: 0x591e_baab_eb14_28ba,
    },
    SeedCase {
        seed: 0x0123_4567_89ab_cdef,
        state: 0xf51a_0d9d_f314_0b97,
        first: 0x21bd_8701_6234_e3ff,
        digest16: 0x5d1d_20c2_96b0_d405,
    },
    SeedCase {
        seed: 0xdead_beef_1234_5678,
        state: 0xdaa3_cb48_b93a_9474,
        first: 0x5e44_0fcb_6b4a_2dce,
        digest16: 0xa01f_dd6f_df35_5ac8,
    },
    SeedCase {
        seed: 0xffff_ffff_ffff_ffff,
        state: 0x892d_a317_ede5_faf7,
        first: 0x9407_0049_2899_9e14,
        digest16: 0xc7c3_3d34_1e32_fdf8,
    },
    SeedCase {
        seed: 0x0000_0000_0000_07ea,
        state: 0x0626_dcb4_5442_093e,
        first: 0x14a1_4288_656b_6059,
        digest16: 0x1bac_2134_8b71_6421,
    },
];

struct StreamCase {
    seed: u64,
    stream: u64,
    state: u64,
    first: u64,
    digest64: u64,
}

const STREAM_CASES_A: [StreamCase; 100] = [
    StreamCase {
        seed: 0xdead_beef_cafe_babe,
        stream: 0x0000_0000_0000_0000,
        state: 0xa31b_9e03_3f35_6838,
        first: 0x1d69_1d44_c9f8_3e1c,
        digest64: 0xb0a2_ea60_2725_a214,
    },
    StreamCase {
        seed: 0x7ce5_38a9_4a49_36d3,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0xe061_7531_354d_d088,
        first: 0xbf00_bcf5_5af9_46e6,
        digest64: 0x72f0_27f5_d8f3_f2ab,
    },
    StreamCase {
        seed: 0x1b1c_b262_c993_b2e8,
        stream: 0x0000_0200_0000_036d,
        state: 0x5360_ec4f_2487_548f,
        first: 0x4c5c_2170_7434_d6e8,
        digest64: 0x6ec6_7372_8947_7cde,
    },
    StreamCase {
        seed: 0xb954_2c1c_48de_2efd,
        stream: 0x0000_0300_0000_0520,
        state: 0xdb31_7dc5_b0fe_81ad,
        first: 0xd372_a178_5ca6_8492,
        digest64: 0x3605_69f7_f34b_face,
    },
    StreamCase {
        seed: 0x578b_a5d5_c828_ab12,
        stream: 0x0000_0400_0000_06d3,
        state: 0xd510_5f90_0afe_bc3a,
        first: 0xaebe_9284_ebd8_0e51,
        digest64: 0xc0e3_600c_1ca6_85ef,
    },
    StreamCase {
        seed: 0xf5c3_1f8f_4773_2727,
        stream: 0x0000_0500_0000_0886,
        state: 0x17bf_3d19_0272_10aa,
        first: 0x7bf9_9552_a70d_5dbe,
        digest64: 0xa70a_187c_503e_b1b3,
    },
    StreamCase {
        seed: 0x93fa_9948_c6bd_a33c,
        stream: 0x0000_0600_0000_0a39,
        state: 0xd913_ba98_323c_6094,
        first: 0xca45_fd0e_4b1d_d764,
        digest64: 0x81a1_f10e_a7be_fa63,
    },
    StreamCase {
        seed: 0x3232_1302_4608_1f51,
        stream: 0x0000_0700_0000_0bec,
        state: 0x7796_1a7e_b72f_b206,
        first: 0x06b9_dca0_934b_b16f,
        digest64: 0x8b56_f532_2535_f303,
    },
    StreamCase {
        seed: 0xd069_8cbb_c552_9b66,
        stream: 0x0000_0800_0000_0d9f,
        state: 0x88af_81c4_7d9a_6d49,
        first: 0xc01d_055a_c93c_d256,
        digest64: 0xa2e8_f861_cc04_9296,
    },
    StreamCase {
        seed: 0x6ea1_0675_449d_177b,
        stream: 0x0000_0900_0000_0f52,
        state: 0xbdc3_74d0_67d1_ec72,
        first: 0xe367_2276_afb3_a466,
        digest64: 0xb954_37f1_cb66_1e20,
    },
    StreamCase {
        seed: 0x0cd8_802e_c3e7_9390,
        stream: 0x0000_0000_0000_0000,
        state: 0xb83e_0a09_5d13_ae78,
        first: 0x37b5_c448_9a5a_a94e,
        digest64: 0x29af_00bf_d4ad_9282,
    },
    StreamCase {
        seed: 0xab0f_f9e8_4332_0fa5,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x513b_ab41_c0f7_ff0a,
        first: 0xce3e_d417_26b0_2edb,
        digest64: 0xdb53_eb1e_e4a0_92d0,
    },
    StreamCase {
        seed: 0x4947_73a1_c27c_8bba,
        stream: 0x0000_0c00_0000_146b,
        state: 0x01c8_cbda_6bc1_153d,
        first: 0xea01_ee94_04c5_acb4,
        digest64: 0x503e_1ed1_791f_1afd,
    },
    StreamCase {
        seed: 0xe77e_ed5b_41c7_07cf,
        stream: 0x0000_0d00_0000_161e,
        state: 0xdf0b_d6be_4e89_6551,
        first: 0xdcbf_7721_ee27_7eb6,
        digest64: 0x4ce1_7588_f615_3747,
    },
    StreamCase {
        seed: 0x85b6_6714_c111_83e4,
        stream: 0x0000_0e00_0000_17d1,
        state: 0xa904_007c_f1bf_f680,
        first: 0xff59_1033_dec9_9946,
        digest64: 0xa3ea_bb02_285a_da10,
    },
    StreamCase {
        seed: 0x23ed_e0ce_405b_fff9,
        stream: 0x0000_0f00_0000_1984,
        state: 0x1897_74b0_b25f_0a23,
        first: 0xa902_c0c8_7d8f_45d0,
        digest64: 0x70bc_bbb7_ad28_3c71,
    },
    StreamCase {
        seed: 0xc225_5a87_bfa6_7c0e,
        stream: 0x0000_1000_0000_1b37,
        state: 0x6126_fcea_59d1_2eee,
        first: 0x05cb_bbd2_321e_00c3,
        digest64: 0xde73_0161_1b07_d3be,
    },
    StreamCase {
        seed: 0x605c_d441_3ef0_f823,
        stream: 0x0000_1100_0000_1cea,
        state: 0xd416_f92a_e381_ead4,
        first: 0xd262_52a5_abfd_8c0c,
        digest64: 0xc57e_1975_0610_81f3,
    },
    StreamCase {
        seed: 0xfe94_4dfa_be3b_7438,
        stream: 0x0000_1200_0000_1e9d,
        state: 0x4132_7f65_3cb1_d8b0,
        first: 0x94de_7d85_c023_ef6f,
        digest64: 0xb5d5_ff2b_2dac_cd08,
    },
    StreamCase {
        seed: 0x9ccb_c7b4_3d85_f04d,
        stream: 0x0000_1300_0000_2050,
        state: 0x4b20_4298_d01a_5add,
        first: 0x92db_0a7a_4dd8_2adb,
        digest64: 0xb54b_7e47_e357_6ae5,
    },
    StreamCase {
        seed: 0x3b03_416d_bcd0_6c62,
        stream: 0x0000_0000_0000_0000,
        state: 0x76c0_68b7_a01b_db6c,
        first: 0x13b2_ef49_a9af_de7a,
        digest64: 0x57b3_7c10_ea20_f72c,
    },
    StreamCase {
        seed: 0xd93a_bb27_3c1a_e877,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0xa005_e74c_2327_3b80,
        first: 0xec25_4337_cee4_7f71,
        digest64: 0xd098_1ad2_ba5e_cad7,
    },
    StreamCase {
        seed: 0x7772_34e0_bb65_648c,
        stream: 0x0000_1600_0000_2569,
        state: 0x9d7a_159c_4e57_6dcb,
        first: 0xafec_88b1_1234_9a96,
        digest64: 0x5c8f_fafb_0c16_f9f4,
    },
    StreamCase {
        seed: 0x15a9_ae9a_3aaf_e0a1,
        stream: 0x0000_1700_0000_271c,
        state: 0x81d5_6e4e_f5ae_0926,
        first: 0x858e_fb92_27de_da38,
        digest64: 0xc64e_e36c_ffb5_161c,
    },
    StreamCase {
        seed: 0xb3e1_2853_b9fa_5cb6,
        stream: 0x0000_1800_0000_28cf,
        state: 0x9c40_8b31_e960_f336,
        first: 0x880a_cd7c_bb78_b3a4,
        digest64: 0xa3ce_3879_add5_feb8,
    },
    StreamCase {
        seed: 0x5218_a20d_3944_d8cb,
        stream: 0x0000_1900_0000_2a82,
        state: 0x97b6_6464_10f5_f42f,
        first: 0xe72e_30d3_5cc6_263b,
        digest64: 0x6f3a_5e9c_2281_1bf4,
    },
    StreamCase {
        seed: 0xf050_1bc6_b88f_54e0,
        stream: 0x0000_1a00_0000_2c35,
        state: 0xfaef_6414_0556_da63,
        first: 0x0b75_31cd_9c53_2808,
        digest64: 0x2b11_7eea_a5fe_cb7c,
    },
    StreamCase {
        seed: 0x8e87_9580_37d9_d0f5,
        stream: 0x0000_1b00_0000_2de8,
        state: 0x2bb4_4d52_5504_f18c,
        first: 0xf833_36d6_5032_3f76,
        digest64: 0xc809_8ed3_c286_343a,
    },
    StreamCase {
        seed: 0x2cbf_0f39_b724_4d0a,
        stream: 0x0000_1c00_0000_2f9b,
        state: 0xb02a_49bb_46e2_d80e,
        first: 0x673d_cb99_8580_dfc7,
        digest64: 0x065b_2fda_475d_3931,
    },
    StreamCase {
        seed: 0xcaf6_88f3_366e_c91f,
        stream: 0x0000_1d00_0000_314e,
        state: 0x6bee_f8c0_0991_2cef,
        first: 0xd48c_f85c_d6fc_a7c6,
        digest64: 0x7ba4_922c_3878_5331,
    },
    StreamCase {
        seed: 0x692e_02ac_b5b9_4534,
        stream: 0x0000_0000_0000_0000,
        state: 0x5b5c_f48c_a0bf_6a25,
        first: 0x9b8b_3bdc_a2ee_c4c3,
        digest64: 0x7af2_30e1_ef16_33b3,
    },
    StreamCase {
        seed: 0x0765_7c66_3503_c149,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x95ad_7e41_71cf_ca18,
        first: 0x26d4_1e76_2ab7_8442,
        digest64: 0xe496_0c97_18e8_6cc1,
    },
    StreamCase {
        seed: 0xa59c_f61f_b44e_3d5e,
        stream: 0x0000_2000_0000_3667,
        state: 0xe44b_6c78_c8ea_5a06,
        first: 0x7eca_8581_bd97_d53f,
        digest64: 0x125f_2cb9_3821_e25e,
    },
    StreamCase {
        seed: 0x43d4_6fd9_3398_b973,
        stream: 0x0000_2100_0000_381a,
        state: 0x820b_55df_b9e3_3fe5,
        first: 0xeb9b_f47e_9584_5d82,
        digest64: 0xaded_ed03_90d9_9be3,
    },
    StreamCase {
        seed: 0xe20b_e992_b2e3_3588,
        stream: 0x0000_2200_0000_39cd,
        state: 0x2b9c_8af0_89fa_ec9a,
        first: 0xdf1e_3afc_3c3f_f6c0,
        digest64: 0x68b8_d24f_22e6_5bed,
    },
    StreamCase {
        seed: 0x8043_634c_322d_b19d,
        stream: 0x0000_2300_0000_3b80,
        state: 0xd414_f905_8c02_5f08,
        first: 0x5a23_be90_1d62_a86c,
        digest64: 0xf03f_6703_9398_ad45,
    },
    StreamCase {
        seed: 0x1e7a_dd05_b178_2db2,
        stream: 0x0000_2400_0000_3d33,
        state: 0x820a_bcf8_fb39_281c,
        first: 0x6f22_af4c_e2c3_1d58,
        digest64: 0x0cd0_0cec_9fc6_ee3c,
    },
    StreamCase {
        seed: 0xbcb2_56bf_30c2_a9c7,
        stream: 0x0000_2500_0000_3ee6,
        state: 0x9c91_9e23_c69b_044b,
        first: 0x93fc_d6ed_d2f8_b6f0,
        digest64: 0x983f_ad1c_bf8d_1583,
    },
    StreamCase {
        seed: 0x5ae9_d078_b00d_25dc,
        stream: 0x0000_2600_0000_4099,
        state: 0x84df_e63f_fab0_7210,
        first: 0x4246_f1e0_2266_036c,
        digest64: 0x62ce_85cb_5340_8cf6,
    },
    StreamCase {
        seed: 0xf921_4a32_2f57_a1f1,
        stream: 0x0000_2700_0000_424c,
        state: 0xf415_4444_480c_9dd9,
        first: 0x6998_0d89_feec_f97c,
        digest64: 0x39c3_9947_f4e8_78bb,
    },
    StreamCase {
        seed: 0x9758_c3eb_aea2_1e06,
        stream: 0x0000_0000_0000_0000,
        state: 0x9626_3903_bcc7_b7b9,
        first: 0x38fb_a264_99fc_01ad,
        digest64: 0x6f1d_e410_7456_3923,
    },
    StreamCase {
        seed: 0x3590_3da5_2dec_9a1b,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x7e48_a908_6de2_8143,
        first: 0xeb8f_addd_f40e_11e4,
        digest64: 0x0e0f_254a_9f20_9b20,
    },
    StreamCase {
        seed: 0xd3c7_b75e_ad37_1630,
        stream: 0x0000_2a00_0000_4765,
        state: 0x8c75_3cb8_9bfe_b0d6,
        first: 0x94dc_82ab_38eb_c40e,
        digest64: 0xfd13_7bba_69f5_d945,
    },
    StreamCase {
        seed: 0x71ff_3118_2c81_9245,
        stream: 0x0000_2b00_0000_4918,
        state: 0x3e02_247c_e73c_658c,
        first: 0x4ca0_2569_338d_224f,
        digest64: 0xc2e8_88d4_4d1c_3eb0,
    },
    StreamCase {
        seed: 0x1036_aad1_abcc_0e5a,
        stream: 0x0000_2c00_0000_4acb,
        state: 0xcd7f_d315_6d35_ced7,
        first: 0xbe58_7320_01ab_5726,
        digest64: 0x2366_1d5b_b5d7_bf20,
    },
    StreamCase {
        seed: 0xae6e_248b_2b16_8a6f,
        stream: 0x0000_2d00_0000_4c7e,
        state: 0x2292_75ec_bd23_9dcc,
        first: 0x3e09_7eb1_92ca_c878,
        digest64: 0xf246_bba5_73ca_47b3,
    },
    StreamCase {
        seed: 0x4ca5_9e44_aa61_0684,
        stream: 0x0000_2e00_0000_4e31,
        state: 0x0c2b_265c_7d28_e4c4,
        first: 0x399c_1ff5_6338_a203,
        digest64: 0x869a_c0ff_b7f8_f805,
    },
    StreamCase {
        seed: 0xeadd_17fe_29ab_8299,
        stream: 0x0000_2f00_0000_4fe4,
        state: 0x9665_83cd_74ba_b407,
        first: 0x355a_49d8_c3a3_16df,
        digest64: 0x59fa_40f6_c862_e546,
    },
    StreamCase {
        seed: 0x8914_91b7_a8f5_feae,
        stream: 0x0000_3000_0000_5197,
        state: 0x5805_3474_0ccd_282c,
        first: 0x940e_8d24_c0c2_4c9f,
        digest64: 0x33e7_0504_a384_a57e,
    },
    StreamCase {
        seed: 0x274c_0b71_2840_7ac3,
        stream: 0x0000_3100_0000_534a,
        state: 0x121f_0ca1_fa6c_5a1c,
        first: 0x5c93_98bb_f1d8_e868,
        digest64: 0x0ec9_86e7_ce1d_59da,
    },
    StreamCase {
        seed: 0xc583_852a_a78a_f6d8,
        stream: 0x0000_0000_0000_0000,
        state: 0x8c6f_d1b5_7f97_b06b,
        first: 0xf7b3_6188_62f9_547f,
        digest64: 0x4672_0620_31fb_86ed,
    },
    StreamCase {
        seed: 0x63ba_fee4_26d5_72ed,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0xef67_327f_4318_b816,
        first: 0xcbe3_cc9b_6a55_2914,
        digest64: 0xb232_0e88_3ba0_0705,
    },
    StreamCase {
        seed: 0x01f2_789d_a61f_ef02,
        stream: 0x0000_3400_0000_5863,
        state: 0x5189_750d_54cd_5b99,
        first: 0x9298_7ed8_732d_4e85,
        digest64: 0x659c_c10d_365a_7e97,
    },
    StreamCase {
        seed: 0xa029_f257_256a_6b17,
        stream: 0x0000_3500_0000_5a16,
        state: 0x5672_3d01_1ac6_969d,
        first: 0x04f1_8abc_84b2_c631,
        digest64: 0x940e_5083_1d8b_f31f,
    },
    StreamCase {
        seed: 0x3e61_6c10_a4b4_e72c,
        stream: 0x0000_3600_0000_5bc9,
        state: 0x26d9_3f5e_05b5_dd73,
        first: 0xe56b_227b_9c15_8d42,
        digest64: 0xfd05_f520_a4da_eaae,
    },
    StreamCase {
        seed: 0xdc98_e5ca_23ff_6341,
        stream: 0x0000_3700_0000_5d7c,
        state: 0x5d30_6440_ff28_94ae,
        first: 0xd01e_8ecf_ad73_9cdc,
        digest64: 0x369c_2e42_819b_05c5,
    },
    StreamCase {
        seed: 0x7ad0_5f83_a349_df56,
        stream: 0x0000_3800_0000_5f2f,
        state: 0x524b_b8fa_ddf8_2931,
        first: 0xe14c_e4f5_0c37_adf7,
        digest64: 0xf3d9_2d80_594a_cdda,
    },
    StreamCase {
        seed: 0x1907_d93d_2294_5b6b,
        stream: 0x0000_3900_0000_60e2,
        state: 0xfebb_7986_9f37_bba9,
        first: 0xf064_da6a_41c9_4955,
        digest64: 0x61ab_0bb2_e718_9b68,
    },
    StreamCase {
        seed: 0xb73f_52f6_a1de_d780,
        stream: 0x0000_3a00_0000_6295,
        state: 0x9f98_0911_be2b_e5d0,
        first: 0xf43e_90aa_25cc_cc57,
        digest64: 0x4fa5_6b3c_1fe5_41d2,
    },
    StreamCase {
        seed: 0x5576_ccb0_2129_5395,
        stream: 0x0000_3b00_0000_6448,
        state: 0x754e_84a2_1ed7_ccf4,
        first: 0x19d8_e733_2938_8d1a,
        digest64: 0x0744_72ae_f755_b925,
    },
    StreamCase {
        seed: 0xf3ae_4669_a073_cfaa,
        stream: 0x0000_0000_0000_0000,
        state: 0x12c0_8dec_c09f_73db,
        first: 0x235b_964e_6d49_ee0b,
        digest64: 0xbc1d_31b7_05c1_f2ec,
    },
    StreamCase {
        seed: 0x91e5_c023_1fbe_4bbf,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x381a_9186_5578_55ce,
        first: 0x59b5_ea47_1593_d9da,
        digest64: 0x17e2_56d6_8e11_8799,
    },
    StreamCase {
        seed: 0x301d_39dc_9f08_c7d4,
        stream: 0x0000_3e00_0000_6961,
        state: 0x5571_3a6e_10c6_9617,
        first: 0xb61e_7a8f_7842_d817,
        digest64: 0xe0f3_90dd_6875_1440,
    },
    StreamCase {
        seed: 0xce54_b396_1e53_43e9,
        stream: 0x0000_3f00_0000_6b14,
        state: 0xf829_305d_8a46_1343,
        first: 0x054e_783d_ecc3_8bb4,
        digest64: 0x864e_65f5_a3c0_8793,
    },
    StreamCase {
        seed: 0x6c8c_2d4f_9d9d_bffe,
        stream: 0x0000_4000_0000_6cc7,
        state: 0x6521_36ad_9929_3267,
        first: 0x45fa_f4f0_a79a_e08a,
        digest64: 0x9995_d02d_09aa_1898,
    },
    StreamCase {
        seed: 0x0ac3_a709_1ce8_3c13,
        stream: 0x0000_4100_0000_6e7a,
        state: 0x7750_2dda_7d14_6142,
        first: 0xa1d0_2e4f_fc14_0891,
        digest64: 0x83e5_b338_22ca_5758,
    },
    StreamCase {
        seed: 0xa8fb_20c2_9c32_b828,
        stream: 0x0000_4200_0000_702d,
        state: 0x8056_0cec_f72d_895f,
        first: 0x04f8_5569_140f_ecf9,
        digest64: 0x5b12_b1c2_c6b6_a1e4,
    },
    StreamCase {
        seed: 0x4732_9a7c_1b7d_343d,
        stream: 0x0000_4300_0000_71e0,
        state: 0x1426_e447_83f0_ec57,
        first: 0x3b06_b686_e919_f7a8,
        digest64: 0x045c_d861_969c_6d8e,
    },
    StreamCase {
        seed: 0xe56a_1435_9ac7_b052,
        stream: 0x0000_4400_0000_7393,
        state: 0xbfee_0c55_81a3_3bcf,
        first: 0x1985_3beb_b386_fbf5,
        digest64: 0x733b_5e5e_ee91_9262,
    },
    StreamCase {
        seed: 0x83a1_8def_1a12_2c67,
        stream: 0x0000_4500_0000_7546,
        state: 0x0909_9443_2127_2db8,
        first: 0xf091_110b_2598_2776,
        digest64: 0x2cbf_57d5_b7d4_bee9,
    },
    StreamCase {
        seed: 0x21d9_07a8_995c_a87c,
        stream: 0x0000_0000_0000_0000,
        state: 0xda34_b56e_ed21_cc2d,
        first: 0x2e71_a655_9a5a_e9f3,
        digest64: 0xc8b0_58f1_a4d2_fe72,
    },
    StreamCase {
        seed: 0xc010_8162_18a7_2491,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x8095_e3cd_ffa7_16ca,
        first: 0x4b10_732d_4da4_4045,
        digest64: 0xc6b1_1ac5_d70b_1817,
    },
    StreamCase {
        seed: 0x5e47_fb1b_97f1_a0a6,
        stream: 0x0000_4800_0000_7a5f,
        state: 0xaf83_2386_8ba2_863b,
        first: 0x4174_59ee_7d47_52db,
        digest64: 0x54a2_a825_dc15_350c,
    },
    StreamCase {
        seed: 0xfc7f_74d5_173c_1cbb,
        stream: 0x0000_4900_0000_7c12,
        state: 0x6b9d_6a3a_76f5_2480,
        first: 0xc668_7f31_8b0d_39fa,
        digest64: 0x0cb7_030d_f9a0_c0e6,
    },
    StreamCase {
        seed: 0x9ab6_ee8e_9686_98d0,
        stream: 0x0000_4a00_0000_7dc5,
        state: 0xf02a_3228_f87e_ca0e,
        first: 0x10e1_971a_5e28_1e62,
        digest64: 0x3c92_b263_4361_e0e4,
    },
    StreamCase {
        seed: 0x38ee_6848_15d1_14e5,
        stream: 0x0000_4b00_0000_7f78,
        state: 0xe979_18e4_c73d_7742,
        first: 0x65c1_9b43_88b5_fd39,
        digest64: 0x989f_3c12_d217_8369,
    },
    StreamCase {
        seed: 0xd725_e201_951b_90fa,
        stream: 0x0000_4c00_0000_812b,
        state: 0xff58_9ce6_f561_3437,
        first: 0x4ed8_4a5d_d73f_124b,
        digest64: 0xc2ce_5ac4_200c_562e,
    },
    StreamCase {
        seed: 0x755d_5bbb_1466_0d0f,
        stream: 0x0000_4d00_0000_82de,
        state: 0x379f_2215_ef6b_3142,
        first: 0xa716_0221_74e3_e8c8,
        digest64: 0x15fd_0e92_6519_ad28,
    },
    StreamCase {
        seed: 0x1394_d574_93b0_8924,
        stream: 0x0000_4e00_0000_8491,
        state: 0xa877_7389_37ff_3998,
        first: 0x4a3d_0ab8_c5a5_a6d5,
        digest64: 0xdc49_8edf_ce63_7bf8,
    },
    StreamCase {
        seed: 0xb1cc_4f2e_12fb_0539,
        stream: 0x0000_4f00_0000_8644,
        state: 0x3aa1_a780_497a_c385,
        first: 0xe8e2_97be_19eb_7195,
        digest64: 0x511a_42ab_55be_262e,
    },
    StreamCase {
        seed: 0x5003_c8e7_9245_814e,
        stream: 0x0000_0000_0000_0000,
        state: 0x2298_6991_63e1_d233,
        first: 0xdc51_76e3_4d4d_2352,
        digest64: 0xde19_bb1f_eeb9_ad97,
    },
    StreamCase {
        seed: 0xee3b_42a1_118f_fd63,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x869b_9fd1_cf7a_c363,
        first: 0xd9a7_ee5a_78ad_aa8a,
        digest64: 0xe254_a8f1_1b3e_9ceb,
    },
    StreamCase {
        seed: 0x8c72_bc5a_90da_7978,
        stream: 0x0000_5200_0000_8b5d,
        state: 0xfb22_a434_dd6c_fc17,
        first: 0xccd1_ae89_307e_6e0e,
        digest64: 0x9846_a04a_bcf1_6eb6,
    },
    StreamCase {
        seed: 0x2aaa_3614_1024_f58d,
        stream: 0x0000_5300_0000_8d10,
        state: 0x8350_0f01_6dab_2226,
        first: 0x269e_7d22_c7d3_f33e,
        digest64: 0x4913_6274_6cf0_762e,
    },
    StreamCase {
        seed: 0xc8e1_afcd_8f6f_71a2,
        stream: 0x0000_5400_0000_8ec3,
        state: 0x0b45_3a8e_7dc0_0621,
        first: 0xed72_a1ce_8ef0_9cb4,
        digest64: 0xa541_ffdf_05bb_1bfc,
    },
    StreamCase {
        seed: 0x6719_2987_0eb9_edb7,
        stream: 0x0000_5500_0000_9076,
        state: 0x3086_10ba_a616_9c4a,
        first: 0x3113_b956_12b1_0028,
        digest64: 0xfb2b_5338_ace9_079a,
    },
    StreamCase {
        seed: 0x0550_a340_8e04_69cc,
        stream: 0x0000_5600_0000_9229,
        state: 0x01f3_9f42_d96a_ae69,
        first: 0xc537_3d2a_e721_11d5,
        digest64: 0xe6e9_dbca_2229_bf7b,
    },
    StreamCase {
        seed: 0xa388_1cfa_0d4e_e5e1,
        stream: 0x0000_5700_0000_93dc,
        state: 0x985c_c2df_882e_4da7,
        first: 0x4307_f0cd_a56d_509f,
        digest64: 0x7227_ba8b_227c_aa84,
    },
    StreamCase {
        seed: 0x41bf_96b3_8c99_61f6,
        stream: 0x0000_5800_0000_958f,
        state: 0x061e_9264_f2a0_351a,
        first: 0xceb7_1645_2ee4_abef,
        digest64: 0xba8a_16eb_f1ff_a575,
    },
    StreamCase {
        seed: 0xdff7_106d_0be3_de0b,
        stream: 0x0000_5900_0000_9742,
        state: 0x8445_e2c3_f790_99c9,
        first: 0x702e_d188_bc18_5093,
        digest64: 0xe2ae_a9da_a40a_854b,
    },
    StreamCase {
        seed: 0x7e2e_8a26_8b2e_5a20,
        stream: 0x0000_0000_0000_0000,
        state: 0x2814_007f_89b7_357a,
        first: 0xc2fb_d056_093c_7558,
        digest64: 0xca07_420a_3d59_8e22,
    },
    StreamCase {
        seed: 0x1c66_03e0_0a78_d635,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x24b1_0b4b_1e45_04a3,
        first: 0x8ee0_eeb9_bb62_c1a0,
        digest64: 0xd9f7_94e6_b6dd_b123,
    },
    StreamCase {
        seed: 0xba9d_7d99_89c3_524a,
        stream: 0x0000_5c00_0000_9c5b,
        state: 0xc01d_b103_e65a_1b94,
        first: 0x2813_00ee_9b53_9779,
        digest64: 0x719e_ecbd_37a5_0258,
    },
    StreamCase {
        seed: 0x58d4_f753_090d_ce5f,
        stream: 0x0000_5d00_0000_9e0e,
        state: 0x80ae_1090_3858_9332,
        first: 0x678b_64c2_4e11_0a09,
        digest64: 0xcda1_1aa4_9392_6073,
    },
    StreamCase {
        seed: 0xf70c_710c_8858_4a74,
        stream: 0x0000_5e00_0000_9fc1,
        state: 0xaa28_0ef5_8caf_0020,
        first: 0xd602_1ffb_a05d_1a9f,
        digest64: 0x727d_7730_7e0d_6d27,
    },
    StreamCase {
        seed: 0x9543_eac6_07a2_c689,
        stream: 0x0000_5f00_0000_a174,
        state: 0x00d1_9977_d404_6a1c,
        first: 0xc9e6_f60d_b482_bc98,
        digest64: 0x7458_afcb_e0cc_6422,
    },
    StreamCase {
        seed: 0x337b_647f_86ed_429e,
        stream: 0x0000_6000_0000_a327,
        state: 0x323a_2b07_00b9_37a0,
        first: 0x9466_0187_1902_20a9,
        digest64: 0x4d6e_863c_7548_1dcf,
    },
    StreamCase {
        seed: 0xd1b2_de39_0637_beb3,
        stream: 0x0000_6100_0000_a4da,
        state: 0x0ff2_d229_335b_1ba2,
        first: 0x4077_e3d0_03cf_2e52,
        digest64: 0xf1e1_1671_db8b_d91b,
    },
    StreamCase {
        seed: 0x6fea_57f2_8582_3ac8,
        stream: 0x0000_6200_0000_a68d,
        state: 0x5252_775e_543f_3515,
        first: 0x48bc_59e7_1a53_4de1,
        digest64: 0x4a2c_8721_c539_2101,
    },
    StreamCase {
        seed: 0x0e21_d1ac_04cc_b6dd,
        stream: 0x0000_6300_0000_a840,
        state: 0xfc93_dc37_6d2e_e4a5,
        first: 0x1fc4_78db_6ad9_e7b5,
        digest64: 0x4be3_a8fb_645f_8764,
    },
];

const STREAM_CASES_B: [StreamCase; 100] = [
    StreamCase {
        seed: 0xdead_beef_cafe_babe,
        stream: 0x0000_0000_0000_0000,
        state: 0xd91a_98da_4b20_824c,
        first: 0x4bd3_c7e0_5d25_ac53,
        digest64: 0xad24_41d9_4f4a_f045,
    },
    StreamCase {
        seed: 0x7ce5_38a9_4a49_36d3,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x450e_a2e6_315b_46b8,
        first: 0x658e_d608_fb45_c441,
        digest64: 0xed2a_193e_469d_0332,
    },
    StreamCase {
        seed: 0x1b1c_b262_c993_b2e8,
        stream: 0x0000_0200_0000_036d,
        state: 0xca63_9ef8_090a_cd31,
        first: 0x8488_98e4_58f1_a84e,
        digest64: 0x678a_e8b7_ebb0_66f9,
    },
    StreamCase {
        seed: 0xb954_2c1c_48de_2efd,
        stream: 0x0000_0300_0000_0520,
        state: 0x5fb5_9435_8ec5_dfad,
        first: 0x2338_2825_ce9f_d74d,
        digest64: 0x6e2f_4b22_b393_5714,
    },
    StreamCase {
        seed: 0x578b_a5d5_c828_ab12,
        stream: 0x0000_0400_0000_06d3,
        state: 0xf212_c550_a301_e276,
        first: 0x8074_8f7d_c7b3_a0b0,
        digest64: 0x6127_f69d_c6cf_4b23,
    },
    StreamCase {
        seed: 0xf5c3_1f8f_4773_2727,
        stream: 0x0000_0500_0000_0886,
        state: 0x750c_b72d_0e43_b5a4,
        first: 0xbffe_5fb9_5af0_5ba0,
        digest64: 0x77f2_0a50_af64_d886,
    },
    StreamCase {
        seed: 0x93fa_9948_c6bd_a33c,
        stream: 0x0000_0600_0000_0a39,
        state: 0x1c9d_4af1_40f7_83b1,
        first: 0x6781_616d_50f2_b422,
        digest64: 0xad0a_ca85_f349_410e,
    },
    StreamCase {
        seed: 0x3232_1302_4608_1f51,
        stream: 0x0000_0700_0000_0bec,
        state: 0x61a2_2006_f2b6_2cbb,
        first: 0xec86_288e_cd2e_9ad0,
        digest64: 0x1cb9_b52b_b5d6_c374,
    },
    StreamCase {
        seed: 0xd069_8cbb_c552_9b66,
        stream: 0x0000_0800_0000_0d9f,
        state: 0xfedd_43d9_8d21_2624,
        first: 0xa7f1_eb38_b461_4aab,
        digest64: 0x8629_6910_60ba_4fa1,
    },
    StreamCase {
        seed: 0x6ea1_0675_449d_177b,
        stream: 0x0000_0900_0000_0f52,
        state: 0x6be0_32c8_2891_2f04,
        first: 0xb88f_6aed_5af4_3b6a,
        digest64: 0x2407_f4e4_43e2_90a2,
    },
    StreamCase {
        seed: 0x0cd8_802e_c3e7_9390,
        stream: 0x0000_0000_0000_0000,
        state: 0x23c0_b23a_18e4_4460,
        first: 0xb57d_f67b_459c_58d4,
        digest64: 0x7351_d498_c839_40b0,
    },
    StreamCase {
        seed: 0xab0f_f9e8_4332_0fa5,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0xfe22_2604_9680_94ae,
        first: 0xfbc7_03b3_ad20_1155,
        digest64: 0x2730_16b6_377a_f1c7,
    },
    StreamCase {
        seed: 0x4947_73a1_c27c_8bba,
        stream: 0x0000_0c00_0000_146b,
        state: 0x61e7_8938_c238_9a0b,
        first: 0x354f_3182_1e0b_b38f,
        digest64: 0x436c_23cd_b12e_2e84,
    },
    StreamCase {
        seed: 0xe77e_ed5b_41c7_07cf,
        stream: 0x0000_0d00_0000_161e,
        state: 0xc41e_e779_b738_bdc6,
        first: 0x4ec3_cc38_efb6_a118,
        digest64: 0x272b_7d67_e1f3_e180,
    },
    StreamCase {
        seed: 0x85b6_6714_c111_83e4,
        stream: 0x0000_0e00_0000_17d1,
        state: 0x303b_3dbe_29e5_3665,
        first: 0xe5d6_d952_3dfd_38dd,
        digest64: 0x1ce6_7e60_156c_e2ff,
    },
    StreamCase {
        seed: 0x23ed_e0ce_405b_fff9,
        stream: 0x0000_0f00_0000_1984,
        state: 0x1035_c4e3_b0fe_863b,
        first: 0xc8ff_2d9b_cffc_249e,
        digest64: 0x2d39_4193_0398_b7e0,
    },
    StreamCase {
        seed: 0xc225_5a87_bfa6_7c0e,
        stream: 0x0000_1000_0000_1b37,
        state: 0x3e46_da6b_66bf_c13e,
        first: 0x02af_971c_c903_1bba,
        digest64: 0x8f94_9589_d9b7_69da,
    },
    StreamCase {
        seed: 0x605c_d441_3ef0_f823,
        stream: 0x0000_1100_0000_1cea,
        state: 0x6b64_0cc5_f6f0_3bbe,
        first: 0x8d35_e089_aa2e_c131,
        digest64: 0x8538_804e_8314_28dc,
    },
    StreamCase {
        seed: 0xfe94_4dfa_be3b_7438,
        stream: 0x0000_1200_0000_1e9d,
        state: 0xbc24_404e_cc2c_c2ff,
        first: 0xc0b4_8346_6c43_28c1,
        digest64: 0x7e02_a639_dad8_6f89,
    },
    StreamCase {
        seed: 0x9ccb_c7b4_3d85_f04d,
        stream: 0x0000_1300_0000_2050,
        state: 0xa5ff_ecff_e436_1f38,
        first: 0x12d4_40de_0e27_7ceb,
        digest64: 0x71dc_e710_f8ff_fc42,
    },
    StreamCase {
        seed: 0x3b03_416d_bcd0_6c62,
        stream: 0x0000_0000_0000_0000,
        state: 0x6f74_a0d5_abde_4a26,
        first: 0x3c70_e82d_d15a_d81d,
        digest64: 0x7143_3801_2800_ddad,
    },
    StreamCase {
        seed: 0xd93a_bb27_3c1a_e877,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x7abb_81f0_c0f9_74a1,
        first: 0x2424_58eb_ece0_4e66,
        digest64: 0x2693_4bc2_ccd1_9c2b,
    },
    StreamCase {
        seed: 0x7772_34e0_bb65_648c,
        stream: 0x0000_1600_0000_2569,
        state: 0xa971_0614_0aef_2f0a,
        first: 0xafa9_901f_fdc2_e79c,
        digest64: 0xd771_b4a2_a808_98eb,
    },
    StreamCase {
        seed: 0x15a9_ae9a_3aaf_e0a1,
        stream: 0x0000_1700_0000_271c,
        state: 0x0d99_3764_61e9_0e8b,
        first: 0x8bed_ac5c_6966_55f7,
        digest64: 0x3eb2_c0e5_fffd_0a4e,
    },
    StreamCase {
        seed: 0xb3e1_2853_b9fa_5cb6,
        stream: 0x0000_1800_0000_28cf,
        state: 0xf8f7_7641_04dc_93cd,
        first: 0x01cb_56a5_07c1_cc8b,
        digest64: 0x64c5_9acb_61ee_d8f7,
    },
    StreamCase {
        seed: 0x5218_a20d_3944_d8cb,
        stream: 0x0000_1900_0000_2a82,
        state: 0x5a5d_dfbf_56ce_279d,
        first: 0x8a9d_d852_cd48_8121,
        digest64: 0x5825_1080_3aae_b1de,
    },
    StreamCase {
        seed: 0xf050_1bc6_b88f_54e0,
        stream: 0x0000_1a00_0000_2c35,
        state: 0x95cc_187b_7e69_8a5f,
        first: 0xa6cc_a7cf_fb69_1538,
        digest64: 0x5766_e5a4_08d5_1584,
    },
    StreamCase {
        seed: 0x8e87_9580_37d9_d0f5,
        stream: 0x0000_1b00_0000_2de8,
        state: 0x0f65_f989_4220_ae86,
        first: 0x4b9d_7105_3aab_d7c9,
        digest64: 0xbfbe_ce5f_c8ca_f202,
    },
    StreamCase {
        seed: 0x2cbf_0f39_b724_4d0a,
        stream: 0x0000_1c00_0000_2f9b,
        state: 0x689b_14c2_a5a3_d78e,
        first: 0x9514_01dd_6efd_cff3,
        digest64: 0x731c_749f_c000_5af6,
    },
    StreamCase {
        seed: 0xcaf6_88f3_366e_c91f,
        stream: 0x0000_1d00_0000_314e,
        state: 0x1670_694e_6989_2a2e,
        first: 0xbcc3_ba42_9b1d_d4d8,
        digest64: 0x3ced_896c_7c1b_b094,
    },
    StreamCase {
        seed: 0x692e_02ac_b5b9_4534,
        stream: 0x0000_0000_0000_0000,
        state: 0x4282_9555_4ba3_01ec,
        first: 0x4f9e_2679_1bb5_a1eb,
        digest64: 0x2f99_06f0_9b53_5e40,
    },
    StreamCase {
        seed: 0x0765_7c66_3503_c149,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x15d3_dbab_d93e_e7b0,
        first: 0xb76c_4e2b_4aed_752c,
        digest64: 0xd53a_0002_df4b_b6a7,
    },
    StreamCase {
        seed: 0xa59c_f61f_b44e_3d5e,
        stream: 0x0000_2000_0000_3667,
        state: 0x200c_bbcb_4ee6_37e4,
        first: 0xb27b_2d54_e45a_77de,
        digest64: 0x2aff_390f_7c22_8b6d,
    },
    StreamCase {
        seed: 0x43d4_6fd9_3398_b973,
        stream: 0x0000_2100_0000_381a,
        state: 0xec8e_f0bf_2de7_11cb,
        first: 0x1e6b_5d2c_ad2e_74eb,
        digest64: 0xc9c3_5af2_e86f_85be,
    },
    StreamCase {
        seed: 0xe20b_e992_b2e3_3588,
        stream: 0x0000_2200_0000_39cd,
        state: 0xcb10_ff2e_4c5a_eec0,
        first: 0x3557_5f82_04b6_3a25,
        digest64: 0x5daa_b2a1_61ab_2206,
    },
    StreamCase {
        seed: 0x8043_634c_322d_b19d,
        stream: 0x0000_2300_0000_3b80,
        state: 0x5ba2_1aef_a8b0_eb20,
        first: 0x6e74_400e_4d09_5a8a,
        digest64: 0x5bf2_f4a3_062d_25de,
    },
    StreamCase {
        seed: 0x1e7a_dd05_b178_2db2,
        stream: 0x0000_2400_0000_3d33,
        state: 0x46bf_5f0b_30a1_7d9b,
        first: 0x1d6b_0759_444e_85a7,
        digest64: 0xfaa1_6cab_2a48_b31c,
    },
    StreamCase {
        seed: 0xbcb2_56bf_30c2_a9c7,
        stream: 0x0000_2500_0000_3ee6,
        state: 0xc7e9_084b_7481_437d,
        first: 0xf63d_21a6_d5db_4b5d,
        digest64: 0x437f_355d_1662_0fe4,
    },
    StreamCase {
        seed: 0x5ae9_d078_b00d_25dc,
        stream: 0x0000_2600_0000_4099,
        state: 0x6ca5_2ae5_6013_1c21,
        first: 0x19d7_417a_8c3c_dfde,
        digest64: 0xe3f7_af83_da3a_f497,
    },
    StreamCase {
        seed: 0xf921_4a32_2f57_a1f1,
        stream: 0x0000_2700_0000_424c,
        state: 0x6dbf_2b23_03dd_18ae,
        first: 0xe382_e326_a1c3_6c67,
        digest64: 0xe41e_3ea2_48e0_e633,
    },
    StreamCase {
        seed: 0x9758_c3eb_aea2_1e06,
        stream: 0x0000_0000_0000_0000,
        state: 0x131f_dc2b_f319_0e35,
        first: 0xaa95_7407_0f46_383d,
        digest64: 0x67e5_2d23_c082_1c0d,
    },
    StreamCase {
        seed: 0x3590_3da5_2dec_9a1b,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x2333_a800_86ef_bd52,
        first: 0x7dd7_d683_bcb7_49ed,
        digest64: 0xe289_8125_4c2b_a11e,
    },
    StreamCase {
        seed: 0xd3c7_b75e_ad37_1630,
        stream: 0x0000_2a00_0000_4765,
        state: 0x9ae2_b4e6_1c8b_334f,
        first: 0xcc7d_279d_4fd1_8b81,
        digest64: 0x96ae_b1f4_6417_6afe,
    },
    StreamCase {
        seed: 0x71ff_3118_2c81_9245,
        stream: 0x0000_2b00_0000_4918,
        state: 0x0dae_f3dd_23c7_b121,
        first: 0xc5c8_3c79_3da3_edb2,
        digest64: 0x356d_4b5c_eb75_6d2c,
    },
    StreamCase {
        seed: 0x1036_aad1_abcc_0e5a,
        stream: 0x0000_2c00_0000_4acb,
        state: 0xbbc2_fcb3_703b_f133,
        first: 0x7006_0e06_56b5_088f,
        digest64: 0x8145_930e_88ef_819c,
    },
    StreamCase {
        seed: 0xae6e_248b_2b16_8a6f,
        stream: 0x0000_2d00_0000_4c7e,
        state: 0xa988_9c5d_2d6d_dd7f,
        first: 0x44fd_fe8e_3c65_b7f2,
        digest64: 0x791b_8d17_0b18_ff14,
    },
    StreamCase {
        seed: 0x4ca5_9e44_aa61_0684,
        stream: 0x0000_2e00_0000_4e31,
        state: 0x63ed_6ee4_b788_ecf3,
        first: 0x664b_2f49_0b4d_84c7,
        digest64: 0x1598_d375_c20f_3c26,
    },
    StreamCase {
        seed: 0xeadd_17fe_29ab_8299,
        stream: 0x0000_2f00_0000_4fe4,
        state: 0xfe94_6def_0858_5a9e,
        first: 0xe262_b252_57a5_4a08,
        digest64: 0x9c94_bf1e_a9a1_e365,
    },
    StreamCase {
        seed: 0x8914_91b7_a8f5_feae,
        stream: 0x0000_3000_0000_5197,
        state: 0xb1ba_85e3_d7a1_9ce6,
        first: 0xb8da_dd8d_a1ee_9267,
        digest64: 0x34ee_3668_d3c3_fb39,
    },
    StreamCase {
        seed: 0x274c_0b71_2840_7ac3,
        stream: 0x0000_3100_0000_534a,
        state: 0x1c09_2666_d506_d1c3,
        first: 0x4471_faeb_1e52_6e08,
        digest64: 0x78d5_06ce_5d34_6f4c,
    },
    StreamCase {
        seed: 0xc583_852a_a78a_f6d8,
        stream: 0x0000_0000_0000_0000,
        state: 0x3851_9fd7_9393_a2bf,
        first: 0x356c_cae6_621c_6983,
        digest64: 0x4fa2_0c99_2019_665e,
    },
    StreamCase {
        seed: 0x63ba_fee4_26d5_72ed,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x56ef_7923_f92d_73d8,
        first: 0x3ff8_aca3_de2b_7360,
        digest64: 0xbf58_4d49_a715_8ebe,
    },
    StreamCase {
        seed: 0x01f2_789d_a61f_ef02,
        stream: 0x0000_3400_0000_5863,
        state: 0xf1a3_a1bb_d76c_83c7,
        first: 0xe683_4e76_67c7_15ef,
        digest64: 0x589c_adf3_8180_3043,
    },
    StreamCase {
        seed: 0xa029_f257_256a_6b17,
        stream: 0x0000_3500_0000_5a16,
        state: 0x757a_62e7_0d89_73de,
        first: 0x8c91_7047_e7ee_5b06,
        digest64: 0x13a3_07b1_8cb9_315c,
    },
    StreamCase {
        seed: 0x3e61_6c10_a4b4_e72c,
        stream: 0x0000_3600_0000_5bc9,
        state: 0xa570_71f5_107f_5d65,
        first: 0x0af8_a225_d8bc_a311,
        digest64: 0x1a5e_d057_b87a_648c,
    },
    StreamCase {
        seed: 0xdc98_e5ca_23ff_6341,
        stream: 0x0000_3700_0000_5d7c,
        state: 0x8198_de18_1805_08b7,
        first: 0x5302_a736_9b7c_470f,
        digest64: 0xde89_a2b0_6e7a_7f89,
    },
    StreamCase {
        seed: 0x7ad0_5f83_a349_df56,
        stream: 0x0000_3800_0000_5f2f,
        state: 0x8979_3834_c05f_eb31,
        first: 0xd155_07f4_ce44_ea7c,
        digest64: 0x040e_2853_f89a_3089,
    },
    StreamCase {
        seed: 0x1907_d93d_2294_5b6b,
        stream: 0x0000_3900_0000_60e2,
        state: 0x60f7_fd6d_af4a_a12e,
        first: 0xd771_20b8_d3f3_0fcb,
        digest64: 0x434e_8030_0776_9107,
    },
    StreamCase {
        seed: 0xb73f_52f6_a1de_d780,
        stream: 0x0000_3a00_0000_6295,
        state: 0xa019_2946_d84b_980e,
        first: 0xb7cb_02ac_c5d6_c4ec,
        digest64: 0x7679_6691_742e_fbcb,
    },
    StreamCase {
        seed: 0x5576_ccb0_2129_5395,
        stream: 0x0000_3b00_0000_6448,
        state: 0x717f_7509_82b8_5a01,
        first: 0xa6da_d077_b17c_609a,
        digest64: 0x8dc2_e225_5711_be0f,
    },
    StreamCase {
        seed: 0xf3ae_4669_a073_cfaa,
        stream: 0x0000_0000_0000_0000,
        state: 0x42a5_d3b5_c24a_909a,
        first: 0xbdba_d042_ba10_2f6b,
        digest64: 0x5ab7_3f84_a6ab_06b8,
    },
    StreamCase {
        seed: 0x91e5_c023_1fbe_4bbf,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0xa930_5b1f_7832_937a,
        first: 0x4719_2679_7f14_b494,
        digest64: 0x0282_7c89_964e_41aa,
    },
    StreamCase {
        seed: 0x301d_39dc_9f08_c7d4,
        stream: 0x0000_3e00_0000_6961,
        state: 0x0551_4efc_04bb_ae5d,
        first: 0x1f08_d959_5d69_e690,
        digest64: 0xa82c_3576_b42e_667b,
    },
    StreamCase {
        seed: 0xce54_b396_1e53_43e9,
        stream: 0x0000_3f00_0000_6b14,
        state: 0x65ce_8843_3ca1_2ac6,
        first: 0x2b74_a09c_ffb8_ee34,
        digest64: 0x08be_4a8d_b5e9_1692,
    },
    StreamCase {
        seed: 0x6c8c_2d4f_9d9d_bffe,
        stream: 0x0000_4000_0000_6cc7,
        state: 0xcf84_7d31_329c_9a42,
        first: 0x8c5d_cbfb_d1b6_b008,
        digest64: 0xe577_d3c2_c970_7466,
    },
    StreamCase {
        seed: 0x0ac3_a709_1ce8_3c13,
        stream: 0x0000_4100_0000_6e7a,
        state: 0x96da_bff9_557b_14ce,
        first: 0x2ec8_35b3_a944_01b4,
        digest64: 0x6c30_d3bd_25f3_a319,
    },
    StreamCase {
        seed: 0xa8fb_20c2_9c32_b828,
        stream: 0x0000_4200_0000_702d,
        state: 0x5351_7155_e7b2_2a5f,
        first: 0xdedb_3d46_6722_2adb,
        digest64: 0xb991_8990_8d98_77f8,
    },
    StreamCase {
        seed: 0x4732_9a7c_1b7d_343d,
        stream: 0x0000_4300_0000_71e0,
        state: 0x7a5b_962c_dba5_dcfd,
        first: 0x2427_60ca_e043_c7d3,
        digest64: 0x7f19_5164_d2ce_e8fb,
    },
    StreamCase {
        seed: 0xe56a_1435_9ac7_b052,
        stream: 0x0000_4400_0000_7393,
        state: 0x7fe6_be0e_767e_fd05,
        first: 0xf79b_bb5c_2187_e562,
        digest64: 0xd813_0f80_a514_2f8e,
    },
    StreamCase {
        seed: 0x83a1_8def_1a12_2c67,
        stream: 0x0000_4500_0000_7546,
        state: 0x7ad2_7aa4_2d40_db73,
        first: 0x4ec8_0d28_9573_0b87,
        digest64: 0x4c01_b886_030f_fe0e,
    },
    StreamCase {
        seed: 0x21d9_07a8_995c_a87c,
        stream: 0x0000_0000_0000_0000,
        state: 0x0ed1_1547_0ccb_a6f2,
        first: 0x2981_432c_e891_67a9,
        digest64: 0xac42_ca4e_a974_9063,
    },
    StreamCase {
        seed: 0xc010_8162_18a7_2491,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x4350_7809_332e_5905,
        first: 0x28f8_d4e9_b243_05d7,
        digest64: 0x72e4_299c_8ab1_ea43,
    },
    StreamCase {
        seed: 0x5e47_fb1b_97f1_a0a6,
        stream: 0x0000_4800_0000_7a5f,
        state: 0x67c1_b8c9_310f_1088,
        first: 0xac3d_f565_c6ee_997f,
        digest64: 0x00e5_b19c_d43d_f3df,
    },
    StreamCase {
        seed: 0xfc7f_74d5_173c_1cbb,
        stream: 0x0000_4900_0000_7c12,
        state: 0xecfc_4c2b_f558_9dbc,
        first: 0x5559_5c8f_6f61_0ad9,
        digest64: 0x9f90_db53_3704_f35c,
    },
    StreamCase {
        seed: 0x9ab6_ee8e_9686_98d0,
        stream: 0x0000_4a00_0000_7dc5,
        state: 0x72e6_afa6_9e47_aee0,
        first: 0x0541_3dbb_1e2a_bc14,
        digest64: 0xa5f8_69d9_338b_1282,
    },
    StreamCase {
        seed: 0x38ee_6848_15d1_14e5,
        stream: 0x0000_4b00_0000_7f78,
        state: 0xe3ae_cb83_298d_41e7,
        first: 0xe4e1_e449_2f01_404f,
        digest64: 0xdb92_ef24_fb0d_de4b,
    },
    StreamCase {
        seed: 0xd725_e201_951b_90fa,
        stream: 0x0000_4c00_0000_812b,
        state: 0x7867_4d7e_4ce1_1721,
        first: 0x34cc_1f28_8853_1c9f,
        digest64: 0x5ec2_6fb5_3b65_df71,
    },
    StreamCase {
        seed: 0x755d_5bbb_1466_0d0f,
        stream: 0x0000_4d00_0000_82de,
        state: 0x0696_e294_2ee5_75bd,
        first: 0x9969_818c_5ca2_28f6,
        digest64: 0x5687_51b2_cf54_28c0,
    },
    StreamCase {
        seed: 0x1394_d574_93b0_8924,
        stream: 0x0000_4e00_0000_8491,
        state: 0x5e39_81ae_3127_32b3,
        first: 0x19b0_ec45_bd6d_b2cf,
        digest64: 0xf3e7_3b49_a360_8be8,
    },
    StreamCase {
        seed: 0xb1cc_4f2e_12fb_0539,
        stream: 0x0000_4f00_0000_8644,
        state: 0xdaaf_b0c8_424d_0f71,
        first: 0x7623_18b1_d900_95a1,
        digest64: 0xbad1_fbea_b06b_45d5,
    },
    StreamCase {
        seed: 0x5003_c8e7_9245_814e,
        stream: 0x0000_0000_0000_0000,
        state: 0xaa6d_4738_967e_e8e1,
        first: 0xc0f6_096b_46fc_76aa,
        digest64: 0xa6b4_212e_e791_69f6,
    },
    StreamCase {
        seed: 0xee3b_42a1_118f_fd63,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0xac95_b233_05b6_1b63,
        first: 0x1515_2fb8_a22a_2f17,
        digest64: 0x4620_9aea_c4ec_692d,
    },
    StreamCase {
        seed: 0x8c72_bc5a_90da_7978,
        stream: 0x0000_5200_0000_8b5d,
        state: 0xbb3e_e13d_eb5a_da0b,
        first: 0x7c1a_03fd_ceca_0eab,
        digest64: 0x3368_4521_81f7_c142,
    },
    StreamCase {
        seed: 0x2aaa_3614_1024_f58d,
        stream: 0x0000_5300_0000_8d10,
        state: 0x3a44_1241_dfaf_972c,
        first: 0x8d04_4820_d11e_e03c,
        digest64: 0xc05e_1d5e_87cb_50b9,
    },
    StreamCase {
        seed: 0xc8e1_afcd_8f6f_71a2,
        stream: 0x0000_5400_0000_8ec3,
        state: 0x895f_b13f_146f_8a21,
        first: 0x7fa3_3be4_cafd_fa00,
        digest64: 0x12d7_dbd0_b59b_7789,
    },
    StreamCase {
        seed: 0x6719_2987_0eb9_edb7,
        stream: 0x0000_5500_0000_9076,
        state: 0x265d_f3a0_c71b_c1a6,
        first: 0xdd1c_f912_a92a_62f8,
        digest64: 0x15c8_b464_45ce_81ce,
    },
    StreamCase {
        seed: 0x0550_a340_8e04_69cc,
        stream: 0x0000_5600_0000_9229,
        state: 0x838e_c58a_56ad_0fb6,
        first: 0x90c3_fe82_1637_2be3,
        digest64: 0xc751_149c_b06f_fea4,
    },
    StreamCase {
        seed: 0xa388_1cfa_0d4e_e5e1,
        stream: 0x0000_5700_0000_93dc,
        state: 0xe856_6561_9790_2664,
        first: 0xe19a_5512_a0f1_465f,
        digest64: 0x3a62_ce24_d386_9504,
    },
    StreamCase {
        seed: 0x41bf_96b3_8c99_61f6,
        stream: 0x0000_5800_0000_958f,
        state: 0xd7c6_7b5d_5eee_e5de,
        first: 0xb0c8_e313_70e5_21ab,
        digest64: 0x2e2d_4525_0bb5_7fa2,
    },
    StreamCase {
        seed: 0xdff7_106d_0be3_de0b,
        stream: 0x0000_5900_0000_9742,
        state: 0x34a9_eaa8_57ec_5c71,
        first: 0x6c75_d010_8eed_0cfa,
        digest64: 0x21fd_0589_36b3_327a,
    },
    StreamCase {
        seed: 0x7e2e_8a26_8b2e_5a20,
        stream: 0x0000_0000_0000_0000,
        state: 0xec9f_750e_329c_653f,
        first: 0x2d7d_3114_1b24_79cc,
        digest64: 0x9d40_e815_a719_3ee5,
    },
    StreamCase {
        seed: 0x1c66_03e0_0a78_d635,
        stream: 0xffff_ffff_ffff_ffff,
        state: 0x6bf4_32cf_81e8_a8b2,
        first: 0x4724_2d25_db2c_79ab,
        digest64: 0x60ce_5152_cdfc_bf88,
    },
    StreamCase {
        seed: 0xba9d_7d99_89c3_524a,
        stream: 0x0000_5c00_0000_9c5b,
        state: 0xb90a_929e_2878_b444,
        first: 0xa453_d0a6_798f_1b5b,
        digest64: 0x08c6_48a2_c6eb_eb41,
    },
    StreamCase {
        seed: 0x58d4_f753_090d_ce5f,
        stream: 0x0000_5d00_0000_9e0e,
        state: 0xc6a0_f9cd_514d_9094,
        first: 0xeb3a_9c4c_ac27_3e5f,
        digest64: 0x07cc_27c7_a1fc_a4f2,
    },
    StreamCase {
        seed: 0xf70c_710c_8858_4a74,
        stream: 0x0000_5e00_0000_9fc1,
        state: 0xf302_da60_2424_bfa4,
        first: 0x4502_123b_cce9_3e9b,
        digest64: 0xe988_224b_543f_a679,
    },
    StreamCase {
        seed: 0x9543_eac6_07a2_c689,
        stream: 0x0000_5f00_0000_a174,
        state: 0x2e32_fe6b_3461_4c9d,
        first: 0xe668_4da4_ed46_8e6b,
        digest64: 0x15a6_7872_2863_0b60,
    },
    StreamCase {
        seed: 0x337b_647f_86ed_429e,
        stream: 0x0000_6000_0000_a327,
        state: 0x1bc4_f1bc_20e4_335e,
        first: 0x4036_3419_af4a_753f,
        digest64: 0xbdae_d9d8_9641_50a3,
    },
    StreamCase {
        seed: 0xd1b2_de39_0637_beb3,
        stream: 0x0000_6100_0000_a4da,
        state: 0xbb89_26a7_1402_97ba,
        first: 0xc39e_572e_e92d_f727,
        digest64: 0x2feb_7c3d_1146_7eda,
    },
    StreamCase {
        seed: 0x6fea_57f2_8582_3ac8,
        stream: 0x0000_6200_0000_a68d,
        state: 0x3316_1a2c_aee3_2e6c,
        first: 0xa524_6167_88c1_624a,
        digest64: 0xa57b_ca2c_9e2b_815a,
    },
    StreamCase {
        seed: 0x0e21_d1ac_04cc_b6dd,
        stream: 0x0000_6300_0000_a840,
        state: 0x2df6_6dd9_ee31_ec82,
        first: 0xe170_c176_d561_2ff3,
        digest64: 0x2867_9b2a_095e_6fa5,
    },
];

struct AdapterLongCase {
    version: u64,
    seed: u64,
    stream: u64,
    state: u64,
    first: u64,
    last: u64,
    digest: u64,
    final_state: u64,
}

const ADAPTER_LONG_CASES: [AdapterLongCase; 2] = [
    AdapterLongCase {
        version: 0x5354_5245_414d_0001,
        seed: 0x1234_5678_9abc_def0,
        stream: 0x0000_0000_0000_0011,
        state: 0xd6ea_cfd7_93fc_79a9,
        first: 0xce11_c7a6_d0cc_7c22,
        last: 0xb1be_0815_0656_4127,
        digest: 0x8aa2_d4cf_0355_ac97,
        final_state: 0x2ded_add3_e18b_6df9,
    },
    AdapterLongCase {
        version: 0x4144_4150_5445_0002,
        seed: 0x0fed_cba9_8765_4321,
        stream: 0x0000_0000_0000_001d,
        state: 0x812b_bbad_b837_89d1,
        first: 0xde25_2650_8a3d_fbf3,
        last: 0x3d83_6f48_07ff_0cbc,
        digest: 0x7725_35b7_9049_8e4c,
        final_state: 0xd82e_99aa_05c6_7e21,
    },
];

struct ForkCase {
    seed: u64,
    stream: u64,
    advance: u32,
    tag: u64,
    parent_state: u64,
    child_state: u64,
    child_first: u64,
}

const FORK_CASES_A: [ForkCase; 4] = [
    ForkCase {
        seed: 0x0000_0000_0000_0007,
        stream: 0x0000_0000_0000_0000,
        advance: 0,
        tag: 0x0000_0000_0000_0001,
        parent_state: 0x72b4_3731_0e70_9548,
        child_state: 0x789e_49ed_2f0d_794b,
        child_first: 0xff3a_3561_00c6_a295,
    },
    ForkCase {
        seed: 0x0000_0000_0000_0007,
        stream: 0x0000_0000_0000_0001,
        advance: 5,
        tag: 0x0000_0000_0000_0000,
        parent_state: 0x9a5c_8d90_8699_9b7b,
        child_state: 0xe6f7_a595_a01b_b300,
        child_first: 0x82f8_3b39_f36e_d74a,
    },
    ForkCase {
        seed: 0x0000_0000_0000_002a,
        stream: 0x0000_0000_0000_0003,
        advance: 13,
        tag: 0xffff_ffff_ffff_ffff,
        parent_state: 0xfe98_b0d0_3a48_f3e1,
        child_state: 0x07f4_3102_25f6_65bc,
        child_first: 0xb8ed_818b_eb05_f68a,
    },
    ForkCase {
        seed: 0x0000_0000_0000_07ea,
        stream: 0x0000_0000_0000_0005,
        advance: 101,
        tag: 0x0123_4567_89ab_cdef,
        parent_state: 0xf1b7_d63e_e32d_a30b,
        child_state: 0x2069_a993_165c_751f,
        child_first: 0x6360_3ade_8698_3d96,
    },
];

const FORK_CASES_B: [ForkCase; 4] = [
    ForkCase {
        seed: 0x0000_0000_0000_0007,
        stream: 0x0000_0000_0000_0000,
        advance: 0,
        tag: 0x0000_0000_0000_0001,
        parent_state: 0x00e8_cbb4_17db_e981,
        child_state: 0xe03d_cca9_f68a_c808,
        child_first: 0x355b_5bf5_241d_fc7c,
    },
    ForkCase {
        seed: 0x0000_0000_0000_0007,
        stream: 0x0000_0000_0000_0001,
        advance: 5,
        tag: 0x0000_0000_0000_0000,
        parent_state: 0xed6f_ebcc_98ef_5356,
        child_state: 0xea93_e07d_50ed_13b5,
        child_first: 0xae7b_c017_3197_28db,
    },
    ForkCase {
        seed: 0x0000_0000_0000_002a,
        stream: 0x0000_0000_0000_0003,
        advance: 13,
        tag: 0xffff_ffff_ffff_ffff,
        parent_state: 0x2518_d101_b58e_afc3,
        child_state: 0xf2e6_3c8d_d885_8463,
        child_first: 0x0b02_f8e7_d761_5205,
    },
    ForkCase {
        seed: 0x0000_0000_0000_07ea,
        stream: 0x0000_0000_0000_0005,
        advance: 101,
        tag: 0x0123_4567_89ab_cdef,
        parent_state: 0xde34_250f_e54e_5261,
        child_state: 0xb541_307a_4f44_6088,
        child_first: 0xb315_2675_1454_7d39,
    },
];

const ADAPTER_RESTORE_SEED_A: u64 = 0x3141_5926_5358_9793;
const ADAPTER_RESTORE_STREAM_A: u64 = 5;
const ADAPTER_RESTORE_INITIAL_A: u64 = 0x15b4_1a48_7fa7_b4d2;
const ADAPTER_RESTORE_STATES_A: [u64; 8] = [
    0x15b4_1a48_7fa7_b4d2,
    0xb3eb_9401_fef2_30e7,
    0x5223_0dbb_7e3c_acfc,
    0x6938_6e5a_fab1_1965,
    0x1e85_48b3_f670_01e3,
    0x8197_2077_b80a_a91b,
    0x1e67_96e1_ba9c_66da,
    0xce7f_7e8b_4dec_2d0d,
];

const ADAPTER_RESTORE_SEED_B: u64 = 0x2718_2818_2845_9045;
const ADAPTER_RESTORE_STREAM_B: u64 = 11;
const ADAPTER_RESTORE_INITIAL_B: u64 = 0x6071_fd38_fc7b_a749;
const ADAPTER_RESTORE_STATES_B: [u64; 8] = [
    0x6071_fd38_fc7b_a749,
    0xfea9_76f2_7bc6_235e,
    0x9ce0_f0ab_fb10_9f73,
    0xb3f6_514b_7785_0bdc,
    0x6943_2ba4_7343_f45a,
    0xcc55_0368_34de_9b92,
    0x6925_79d2_3770_5951,
    0x193d_617b_cac0_1f84,
];

const NEXT_U32_INITIAL: u64 = 0x0bad_f00d_cafe_babe;
const NEXT_U32_VALUES: [u32; 8] = [
    0x41f4_27b3,
    0x2eaa_a8c4,
    0xd203_8447,
    0xb6ef_479a,
    0x6567_fb33,
    0x90c6_2fc4,
    0x9dbc_6728,
    0xb107_bf1b,
];

struct BelowCase {
    initial_state: u64,
    bound: u64,
    results: &'static [u64],
    cumulative_draws: &'static [u64],
    final_state: u64,
    expects_rejection: bool,
}

const LEMIRE_BELOW_CASES: &[BelowCase] = &[
    BelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_0001,
        results: &[
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    BelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_0002,
        results: &[
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    BelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_0003,
        results: &[
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0002,
            0x0000_0000_0000_0002,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    BelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_0006,
        results: &[
            0x0000_0000_0000_0002,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0004,
            0x0000_0000_0000_0004,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    BelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_000a,
        results: &[
            0x0000_0000_0000_0004,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0002,
            0x0000_0000_0000_0002,
            0x0000_0000_0000_0006,
            0x0000_0000_0000_0007,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    BelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_03e8,
        results: &[
            0x0000_0000_0000_01ca,
            0x0000_0000_0000_0087,
            0x0000_0000_0000_00be,
            0x0000_0000_0000_00c2,
            0x0000_0000_0000_00ff,
            0x0000_0000_0000_0113,
            0x0000_0000_0000_02ae,
            0x0000_0000_0000_02f5,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    BelowCase {
        initial_state: 0x0000_0000_0000_000c,
        bound: 0x8000_0000_0000_0001,
        results: &[
            0x6d13_c3f3_f95c_7fb7,
            0x11d5_77a4_b0f1_9f18,
            0x77b8_a11d_33e2_808a,
            0x569b_e7e9_87f8_bfa6,
            0x0893_e1da_55df_35f9,
            0x4cd7_a9de_5f25_130b,
            0x17a3_30d0_10d0_4f5d,
            0x4f6e_e0ea_6f06_388b,
        ],
        cumulative_draws: &[5, 7, 11, 12, 14, 15, 16, 18],
        final_state: 0x1fe6_8f0a_f33c_b986,
        expects_rejection: true,
    },
    BelowCase {
        initial_state: 0x61c8_8646_80b5_83eb,
        bound: 0xffff_ffff_ffff_ffff,
        results: &[
            0xe220_a839_7b1d_cdae,
            0x6e78_9e6a_a1b9_65f3,
            0x06c4_5d18_8009_454e,
            0xf88b_b8a8_724c_81eb,
            0x1b39_896a_51a8_749a,
            0x53cb_9f0c_747e_a2e9,
            0x2c82_9abe_1f45_32e0,
            0xc584_133a_c916_ab3b,
        ],
        cumulative_draws: &[2, 3, 4, 5, 6, 7, 8, 9],
        final_state: 0xf1bb_cdcb_fa53_e0a8,
        expects_rejection: true,
    },
    BelowCase {
        initial_state: 0x7777_7777_7777_7777,
        bound: 0xffff_ffff_ffff_ffff,
        results: &[
            0x239d_3e47_8407_cbd3,
            0x37bc_f968_1b07_9c62,
            0xf3b7_3174_ed82_1192,
            0xfe80_9933_3d19_815e,
            0x7c0f_bb48_1f18_e8d1,
            0x6e2d_662d_3a5e_2716,
            0x33b2_bd25_bfe3_f397,
            0x9e4f_ed41_6b57_4ecb,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x6933_4543_71cb_581f,
        expects_rejection: false,
    },
];

struct GenBelowCase {
    initial_state: u64,
    bound: u64,
    results: &'static [u64],
    cumulative_draws: &'static [u64],
    final_state: u64,
    expects_rejection: bool,
}

const MODULO_GEN_BELOW_CASES: &[GenBelowCase] = &[
    GenBelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_0001,
        results: &[
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    GenBelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_0002,
        results: &[
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0000,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    GenBelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_0003,
        results: &[
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0002,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0002,
            0x0000_0000_0000_0000,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    GenBelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_0006,
        results: &[
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0004,
            0x0000_0000_0000_0003,
            0x0000_0000_0000_0005,
            0x0000_0000_0000_0000,
            0x0000_0000_0000_0002,
            0x0000_0000_0000_0000,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    GenBelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_000a,
        results: &[
            0x0000_0000_0000_0003,
            0x0000_0000_0000_0003,
            0x0000_0000_0000_0006,
            0x0000_0000_0000_0001,
            0x0000_0000_0000_0003,
            0x0000_0000_0000_0006,
            0x0000_0000_0000_0004,
            0x0000_0000_0000_0000,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    GenBelowCase {
        initial_state: 0x1122_3344_5566_7788,
        bound: 0x0000_0000_0000_03e8,
        results: &[
            0x0000_0000_0000_0111,
            0x0000_0000_0000_03a5,
            0x0000_0000_0000_0218,
            0x0000_0000_0000_0349,
            0x0000_0000_0000_03cd,
            0x0000_0000_0000_01a0,
            0x0000_0000_0000_01ee,
            0x0000_0000_0000_01fe,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x02de_0110_4fba_5830,
        expects_rejection: false,
    },
    GenBelowCase {
        initial_state: 0x0000_0000_0000_000e,
        bound: 0x8000_0000_0000_0001,
        results: &[
            0x2902_10c9_5845_4e91,
            0x6672_8348_c281_2b96,
            0x4bb2_1455_5e5d_0aa7,
            0x784a_9323_20aa_cc0a,
            0x1137_fc77_259c_c6e0,
            0x422e_5bb1_367b_c94d,
            0x1764_2bcb_4441_1535,
            0x54da_de27_7d73_9702,
        ],
        cumulative_draws: &[4, 5, 8, 9, 10, 12, 15, 16],
        final_state: 0xe377_9b97_f4a7_c15e,
        expects_rejection: true,
    },
    GenBelowCase {
        initial_state: 0x61c8_8646_80b5_83eb,
        bound: 0xffff_ffff_ffff_ffff,
        results: &[
            0xe220_a839_7b1d_cdaf,
            0x6e78_9e6a_a1b9_65f4,
            0x06c4_5d18_8009_454f,
            0xf88b_b8a8_724c_81ec,
            0x1b39_896a_51a8_749b,
            0x53cb_9f0c_747e_a2ea,
            0x2c82_9abe_1f45_32e1,
            0xc584_133a_c916_ab3c,
        ],
        cumulative_draws: &[2, 3, 4, 5, 6, 7, 8, 9],
        final_state: 0xf1bb_cdcb_fa53_e0a8,
        expects_rejection: true,
    },
    GenBelowCase {
        initial_state: 0x7777_7777_7777_7777,
        bound: 0xffff_ffff_ffff_ffff,
        results: &[
            0x239d_3e47_8407_cbd4,
            0x37bc_f968_1b07_9c63,
            0xf3b7_3174_ed82_1193,
            0xfe80_9933_3d19_815f,
            0x7c0f_bb48_1f18_e8d2,
            0x6e2d_662d_3a5e_2717,
            0x33b2_bd25_bfe3_f398,
            0x9e4f_ed41_6b57_4ecc,
        ],
        cumulative_draws: &[1, 2, 3, 4, 5, 6, 7, 8],
        final_state: 0x6933_4543_71cb_581f,
        expects_rejection: false,
    },
];

struct RangeCall {
    lo: i64,
    hi: i64,
    expected: i64,
    cumulative_draws: u64,
}

const RANGE_INITIAL: u64 = 0x1010_1010_1010_1010;
const RANGE_CALLS: [RangeCall; 9] = [
    RangeCall {
        lo: -5,
        hi: 5,
        expected: 2,
        cumulative_draws: 1,
    },
    RangeCall {
        lo: 0,
        hi: 0,
        expected: 0,
        cumulative_draws: 2,
    },
    RangeCall {
        lo: -1_000_000,
        hi: 1_000_000,
        expected: -849_538,
        cumulative_draws: 3,
    },
    RangeCall {
        lo: -4_611_686_018_427_387_904,
        hi: 4_611_686_018_427_387_904,
        expected: 4_315_165_472_693_483_938,
        cumulative_draws: 5,
    },
    RangeCall {
        lo: i64::MIN,
        hi: -9_223_372_036_854_775_806,
        expected: i64::MIN,
        cumulative_draws: 6,
    },
    RangeCall {
        lo: 9_223_372_036_854_775_797,
        hi: i64::MAX,
        expected: 9_223_372_036_854_775_804,
        cumulative_draws: 7,
    },
    RangeCall {
        lo: -1,
        hi: 1,
        expected: 1,
        cumulative_draws: 8,
    },
    RangeCall {
        lo: 42,
        hi: 42,
        expected: 42,
        cumulative_draws: 9,
    },
    RangeCall {
        lo: 0,
        hi: 1,
        expected: 0,
        cumulative_draws: 10,
    },
];

struct BetweenCall {
    low: u64,
    high: u64,
    expected: u64,
    cumulative_draws: u64,
}

const BETWEEN_INITIAL: u64 = 0x2020_2020_2020_2020;
const BETWEEN_CALLS: [BetweenCall; 7] = [
    BetweenCall {
        low: 0x0000_0000_0000_0003,
        high: 0x0000_0000_0000_0005,
        expected: 0x0000_0000_0000_0003,
        cumulative_draws: 1,
    },
    BetweenCall {
        low: 0x0000_0000_0000_0000,
        high: 0x0000_0000_0000_0000,
        expected: 0x0000_0000_0000_0000,
        cumulative_draws: 2,
    },
    BetweenCall {
        low: 0x0000_0000_0000_0000,
        high: 0x0000_0000_0000_0001,
        expected: 0x0000_0000_0000_0001,
        cumulative_draws: 3,
    },
    BetweenCall {
        low: 0x0000_0000_0000_0064,
        high: 0x0000_0000_0000_00c8,
        expected: 0x0000_0000_0000_008b,
        cumulative_draws: 4,
    },
    BetweenCall {
        low: 0xffff_ffff_ffff_fffa,
        high: 0xffff_ffff_ffff_ffff,
        expected: 0xffff_ffff_ffff_fffc,
        cumulative_draws: 5,
    },
    BetweenCall {
        low: 0x0000_0000_0000_0007,
        high: 0x0000_0000_0000_0007,
        expected: 0x0000_0000_0000_0007,
        cumulative_draws: 6,
    },
    BetweenCall {
        low: 0x0000_0000_000f_4240,
        high: 0x0000_0000_000f_4243,
        expected: 0x0000_0000_000f_4243,
        cumulative_draws: 7,
    },
];

const F64_INITIAL: u64 = 0x3030_3030_3030_3030;
const F64_BITS: [u64; 8] = [
    0x3fe6_4510_a6fd_8091,
    0x3fd9_1fba_7e11_a66a,
    0x3fee_cdf4_3711_1b52,
    0x3fd3_8b5c_4575_29b6,
    0x3fc7_0e44_81fb_2e60,
    0x3fe6_b7f8_e587_71a6,
    0x3fd1_7f35_07e6_1334,
    0x3fdd_8fd3_3558_4352,
];
const UNIT_INITIAL: u64 = 0x4040_4040_4040_4040;
const UNIT_BITS: [u64; 8] = [
    0x3fc9_c24f_2499_0eb4,
    0x3fde_e3ac_b5e4_8752,
    0x3fd8_65ca_68ec_3242,
    0x3fe5_eb6b_ee11_939d,
    0x3fd6_87c4_a468_2024,
    0x3fc5_e11f_3a17_4c80,
    0x3fe9_2e5e_e6be_b2fc,
    0x3fc9_8af3_082c_c000,
];

struct LemireChanceCall {
    num: u64,
    den: u64,
    expected: bool,
    cumulative_draws: u64,
}

const LEMIRE_CHANCE_INITIAL: u64 = 0x5050_5050_5050_5050;
const LEMIRE_CHANCE_CALLS: [LemireChanceCall; 8] = [
    LemireChanceCall {
        num: 0,
        den: 10,
        expected: false,
        cumulative_draws: 1,
    },
    LemireChanceCall {
        num: 10,
        den: 10,
        expected: true,
        cumulative_draws: 2,
    },
    LemireChanceCall {
        num: 0,
        den: 1,
        expected: false,
        cumulative_draws: 3,
    },
    LemireChanceCall {
        num: 1,
        den: 1,
        expected: true,
        cumulative_draws: 4,
    },
    LemireChanceCall {
        num: 1,
        den: 4,
        expected: false,
        cumulative_draws: 5,
    },
    LemireChanceCall {
        num: 3,
        den: 4,
        expected: true,
        cumulative_draws: 6,
    },
    LemireChanceCall {
        num: 2,
        den: 3,
        expected: true,
        cumulative_draws: 7,
    },
    LemireChanceCall {
        num: 7,
        den: 16,
        expected: false,
        cumulative_draws: 8,
    },
];

struct LemireChanceF64Call {
    bits: u64,
    expected: bool,
    cumulative_draws: u64,
}

const LEMIRE_CHANCE_F64_INITIAL: u64 = 0x6060_6060_6060_6060;
const LEMIRE_CHANCE_F64_CALLS: [LemireChanceF64Call; 8] = [
    LemireChanceF64Call {
        bits: 0x0000_0000_0000_0000,
        expected: false,
        cumulative_draws: 0,
    },
    LemireChanceF64Call {
        bits: 0x8000_0000_0000_0000,
        expected: false,
        cumulative_draws: 0,
    },
    LemireChanceF64Call {
        bits: 0x3ff0_0000_0000_0000,
        expected: true,
        cumulative_draws: 0,
    },
    LemireChanceF64Call {
        bits: 0x3ff8_0000_0000_0000,
        expected: true,
        cumulative_draws: 0,
    },
    LemireChanceF64Call {
        bits: 0x7ff8_0000_0000_0000,
        expected: false,
        cumulative_draws: 1,
    },
    LemireChanceF64Call {
        bits: 0x3fe0_0000_0000_0000,
        expected: false,
        cumulative_draws: 2,
    },
    LemireChanceF64Call {
        bits: 0x3fd0_0000_0000_0000,
        expected: false,
        cumulative_draws: 3,
    },
    LemireChanceF64Call {
        bits: 0x0000_0000_0000_0000,
        expected: false,
        cumulative_draws: 3,
    },
];

struct ShuffleCase {
    len: usize,
    expected: &'static [u32],
    cumulative_draws: u64,
}

const SHUFFLE_INITIAL: u64 = 0x7070_7070_7070_7070;
const SHUFFLE_CASES: [ShuffleCase; 5] = [
    ShuffleCase {
        len: 8,
        expected: &[4, 7, 5, 0, 3, 2, 1, 6],
        cumulative_draws: 7,
    },
    ShuffleCase {
        len: 16,
        expected: &[1, 2, 10, 7, 3, 11, 12, 6, 9, 14, 5, 8, 15, 4, 0, 13],
        cumulative_draws: 22,
    },
    ShuffleCase {
        len: 0,
        expected: &[],
        cumulative_draws: 22,
    },
    ShuffleCase {
        len: 1,
        expected: &[0],
        cumulative_draws: 22,
    },
    ShuffleCase {
        len: 5,
        expected: &[3, 2, 0, 4, 1],
        cumulative_draws: 26,
    },
];

struct ModuloChanceCall {
    num: u32,
    den: u32,
    expected: bool,
    cumulative_draws: u64,
}

const MODULO_CHANCE_INITIAL: u64 = 0x8080_8080_8080_8080;
const MODULO_CHANCE_CALLS: [ModuloChanceCall; 8] = [
    ModuloChanceCall {
        num: 0,
        den: 10,
        expected: false,
        cumulative_draws: 0,
    },
    ModuloChanceCall {
        num: 10,
        den: 10,
        expected: true,
        cumulative_draws: 0,
    },
    ModuloChanceCall {
        num: 0,
        den: 1,
        expected: false,
        cumulative_draws: 0,
    },
    ModuloChanceCall {
        num: 1,
        den: 1,
        expected: true,
        cumulative_draws: 0,
    },
    ModuloChanceCall {
        num: 1,
        den: 4,
        expected: false,
        cumulative_draws: 1,
    },
    ModuloChanceCall {
        num: 3,
        den: 4,
        expected: false,
        cumulative_draws: 2,
    },
    ModuloChanceCall {
        num: 2,
        den: 3,
        expected: true,
        cumulative_draws: 3,
    },
    ModuloChanceCall {
        num: 7,
        den: 16,
        expected: false,
        cumulative_draws: 4,
    },
];

#[test]
fn stream_scheme_versions_are_consumer_supplied() {
    let a = StreamScheme::new(SYNTH_A_VERSION);
    let b = StreamScheme::new(SYNTH_B_VERSION);
    assert_eq!(a.version(), SYNTH_A_VERSION);
    assert_eq!(b.version(), SYNTH_B_VERSION);
    assert_ne!(a, b);
    assert_ne!(a.seed_state(7), b.seed_state(7));
    assert_ne!(a.stream_state(7, 3), b.stream_state(7, 3));
    assert_eq!(
        StreamScheme::fork_state(123, 45),
        StreamScheme::fork_state(123, 45)
    );
}

#[test]
fn lemire_adapter_seed_cases_match_reference() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    for case in &SEED_CASES_A {
        let mut rng = LemireStreamRng::from_seed(scheme, case.seed);
        assert_eq!(rng.scheme(), scheme);
        assert_eq!(rng.raw_state(), case.state);
        assert_eq!(scheme.seed_state(case.seed), case.state);
        assert_eq!(rng.draws(), 0);
        let mut draws = Vec::with_capacity(16);
        for _ in 0..16 {
            draws.push(rng.next_u64());
        }
        assert_eq!(draws[0], case.first);
        assert_eq!(digest_u64(&draws), case.digest16);
        assert_eq!(rng.draws(), 16);
    }
}

#[test]
fn modulo_adapter_seed_cases_match_reference() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    for case in &SEED_CASES_B {
        let mut rng = ModuloStreamRng::from_seed(scheme, case.seed);
        assert_eq!(rng.scheme(), scheme);
        assert_eq!(rng.raw_state(), case.state);
        assert_eq!(scheme.seed_state(case.seed), case.state);
        assert_eq!(rng.draws(), 0);
        let mut draws = Vec::with_capacity(16);
        for _ in 0..16 {
            draws.push(rng.next_u64());
        }
        assert_eq!(draws[0], case.first);
        assert_eq!(digest_u64(&draws), case.digest16);
        assert_eq!(rng.draws(), 16);
    }
}

#[test]
fn lemire_adapter_hundred_stream_pairs_match_reference() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    assert_eq!(STREAM_CASES_A.len(), 100);
    for case in &STREAM_CASES_A {
        let mut rng = LemireStreamRng::for_stream(scheme, case.seed, case.stream);
        assert_eq!(rng.raw_state(), case.state);
        assert_eq!(scheme.stream_state(case.seed, case.stream), case.state);
        let mut draws = Vec::with_capacity(64);
        for _ in 0..64 {
            draws.push(rng.next_u64());
        }
        assert_eq!(draws[0], case.first);
        assert_eq!(digest_u64(&draws), case.digest64);
        assert_eq!(rng.draws(), 64);
    }
}

#[test]
fn modulo_adapter_hundred_stream_pairs_match_reference() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    assert_eq!(STREAM_CASES_B.len(), 100);
    for case in &STREAM_CASES_B {
        let mut rng = ModuloStreamRng::for_stream(scheme, case.seed, case.stream);
        assert_eq!(rng.raw_state(), case.state);
        assert_eq!(scheme.stream_state(case.seed, case.stream), case.state);
        let mut draws = Vec::with_capacity(64);
        for _ in 0..64 {
            draws.push(rng.next_u64());
        }
        assert_eq!(draws[0], case.first);
        assert_eq!(digest_u64(&draws), case.digest64);
        assert_eq!(rng.draws(), 64);
    }
}

#[test]
fn adapter_long_streams_match_reference() {
    for case in &ADAPTER_LONG_CASES {
        let scheme = StreamScheme::new(case.version);
        let (initial_state, draws, final_state, total_draws) = if case.version == SYNTH_A_VERSION {
            let mut rng = LemireStreamRng::for_stream(scheme, case.seed, case.stream);
            let initial_state = rng.raw_state();
            let mut draws = Vec::with_capacity(10_000);
            for _ in 0..10_000 {
                draws.push(rng.next_u64());
            }
            (initial_state, draws, rng.raw_state(), rng.draws())
        } else {
            assert_eq!(case.version, SYNTH_B_VERSION);
            let mut rng = ModuloStreamRng::for_stream(scheme, case.seed, case.stream);
            let initial_state = rng.raw_state();
            let mut draws = Vec::with_capacity(10_000);
            for _ in 0..10_000 {
                draws.push(rng.next_u64());
            }
            (initial_state, draws, rng.raw_state(), rng.draws())
        };
        assert_eq!(initial_state, case.state);
        assert_eq!(draws[0], case.first);
        assert_eq!(draws[9_999], case.last);
        assert_eq!(digest_u64(&draws), case.digest);
        assert_eq!(final_state, case.final_state);
        assert_eq!(total_draws, 10_000);
    }
}

#[test]
fn lemire_adapter_forks_match_reference_and_leave_parent_untouched() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    for case in &FORK_CASES_A {
        let mut parent = LemireStreamRng::for_stream(scheme, case.seed, case.stream);
        let mut untouched = parent.clone();
        for _ in 0..case.advance {
            let _ = parent.next_u64();
            let _ = untouched.next_u64();
        }
        assert_eq!(parent.raw_state(), case.parent_state);
        assert_eq!(parent.draws(), u64::from(case.advance));
        let parent_state = parent.raw_state();
        let mut child = parent.fork(case.tag);
        assert_eq!(parent.raw_state(), parent_state);
        assert_eq!(parent.draws(), u64::from(case.advance));
        assert_eq!(child.scheme(), scheme);
        assert_eq!(child.raw_state(), case.child_state);
        assert_eq!(child.draws(), 0);
        assert_eq!(child.next_u64(), case.child_first);
        assert_eq!(parent.next_u64(), untouched.next_u64());
    }
}

#[test]
fn modulo_adapter_forks_match_reference_and_leave_parent_untouched() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    for case in &FORK_CASES_B {
        let mut parent = ModuloStreamRng::for_stream(scheme, case.seed, case.stream);
        let mut untouched = parent.clone();
        for _ in 0..case.advance {
            let _ = parent.next_u64();
            let _ = untouched.next_u64();
        }
        assert_eq!(parent.raw_state(), case.parent_state);
        assert_eq!(parent.draws(), u64::from(case.advance));
        let parent_state = parent.raw_state();
        let mut child = parent.fork(case.tag);
        assert_eq!(parent.raw_state(), parent_state);
        assert_eq!(parent.draws(), u64::from(case.advance));
        assert_eq!(child.scheme(), scheme);
        assert_eq!(child.raw_state(), case.child_state);
        assert_eq!(child.draws(), 0);
        assert_eq!(child.next_u64(), case.child_first);
        assert_eq!(parent.next_u64(), untouched.next_u64());
    }
}

#[test]
fn lemire_adapter_restore_at_varying_offsets_continues_identically() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    for (index, &offset) in RESTORE_OFFSETS.iter().enumerate() {
        let mut uninterrupted =
            LemireStreamRng::for_stream(scheme, ADAPTER_RESTORE_SEED_A, ADAPTER_RESTORE_STREAM_A);
        assert_eq!(uninterrupted.raw_state(), ADAPTER_RESTORE_INITIAL_A);
        for _ in 0..offset {
            let _ = uninterrupted.next_u64();
        }
        assert_eq!(uninterrupted.raw_state(), ADAPTER_RESTORE_STATES_A[index]);
        assert_eq!(uninterrupted.draws(), offset);

        let mut restored =
            LemireStreamRng::restore(scheme, uninterrupted.raw_state(), uninterrupted.draws());
        assert_eq!(restored.scheme(), scheme);
        for _ in 0..64 {
            assert_eq!(restored.next_u64(), uninterrupted.next_u64());
        }
        assert_eq!(restored.draws(), offset + 64);
        assert_eq!(restored.raw_state(), uninterrupted.raw_state());
    }
}

#[test]
fn modulo_adapter_restore_at_varying_offsets_continues_identically() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    for (index, &offset) in RESTORE_OFFSETS.iter().enumerate() {
        let mut uninterrupted =
            ModuloStreamRng::for_stream(scheme, ADAPTER_RESTORE_SEED_B, ADAPTER_RESTORE_STREAM_B);
        assert_eq!(uninterrupted.raw_state(), ADAPTER_RESTORE_INITIAL_B);
        for _ in 0..offset {
            let _ = uninterrupted.next_u64();
        }
        assert_eq!(uninterrupted.raw_state(), ADAPTER_RESTORE_STATES_B[index]);
        assert_eq!(uninterrupted.draws(), offset);

        let mut restored =
            ModuloStreamRng::restore(scheme, uninterrupted.raw_state(), uninterrupted.draws());
        assert_eq!(restored.scheme(), scheme);
        for _ in 0..64 {
            assert_eq!(restored.next_u64(), uninterrupted.next_u64());
        }
        assert_eq!(restored.draws(), offset + 64);
        assert_eq!(restored.raw_state(), uninterrupted.raw_state());
    }
}

#[test]
fn adapter_next_u32_takes_the_high_half_of_a_u64_draw() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut lemire = LemireStreamRng::from_raw_state(scheme, NEXT_U32_INITIAL);
    let mut values = Vec::new();
    for _ in 0..8 {
        values.push(lemire.next_u32());
    }
    assert_eq!(values.as_slice(), &NEXT_U32_VALUES);
    assert_eq!(lemire.draws(), 8);

    let mut modulo = ModuloStreamRng::from_raw_state(scheme, NEXT_U32_INITIAL);
    let mut values = Vec::new();
    for _ in 0..8 {
        values.push(modulo.next_u32());
    }
    assert_eq!(values.as_slice(), &NEXT_U32_VALUES);
    assert_eq!(modulo.draws(), 8);
}

#[test]
fn lemire_adapter_below_matches_reference_including_rejections() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    for case in LEMIRE_BELOW_CASES {
        let mut rng = LemireStreamRng::from_raw_state(scheme, case.initial_state);
        for (index, &expected) in case.results.iter().enumerate() {
            let value = rng.below(case.bound);
            assert_eq!(value, expected);
            assert!(value < case.bound);
            assert_eq!(rng.draws(), case.cumulative_draws[index]);
        }
        assert_eq!(rng.raw_state(), case.final_state);
        let calls = case.results.len() as u64;
        assert_eq!(rng.draws() > calls, case.expects_rejection);
    }
}

#[test]
fn modulo_adapter_gen_below_matches_reference_including_rejections() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    for case in MODULO_GEN_BELOW_CASES {
        let mut rng = ModuloStreamRng::from_raw_state(scheme, case.initial_state);
        for (index, &expected) in case.results.iter().enumerate() {
            let value = rng.gen_below(case.bound);
            assert_eq!(value, expected);
            assert!(value < case.bound);
            assert_eq!(rng.draws(), case.cumulative_draws[index]);
        }
        assert_eq!(rng.raw_state(), case.final_state);
        let calls = case.results.len() as u64;
        assert_eq!(rng.draws() > calls, case.expects_rejection);
    }
}

#[test]
fn adapter_bound_one_consumes_one_draw_unlike_core_primitives() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut lemire = LemireStreamRng::from_raw_state(scheme, 0x1234_5678_9abc_def0);
    let before = lemire.raw_state();
    assert_eq!(lemire.below(1), 0);
    assert_eq!(lemire.draws(), 1);
    assert_ne!(lemire.raw_state(), before);

    let mut modulo = ModuloStreamRng::from_raw_state(scheme, 0x1234_5678_9abc_def0);
    let before = modulo.raw_state();
    assert_eq!(modulo.gen_below(1), 0);
    assert_eq!(modulo.draws(), 1);
    assert_ne!(modulo.raw_state(), before);
}

#[test]
fn lemire_adapter_range_i64_matches_reference() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut rng = LemireStreamRng::from_raw_state(scheme, RANGE_INITIAL);
    for call in &RANGE_CALLS {
        let value = rng.range_i64(call.lo, call.hi);
        assert_eq!(value, call.expected);
        assert!(value >= call.lo && value <= call.hi);
        assert_eq!(rng.draws(), call.cumulative_draws);
    }
}

#[test]
fn modulo_adapter_between_matches_reference() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    let mut rng = ModuloStreamRng::from_raw_state(scheme, BETWEEN_INITIAL);
    for call in &BETWEEN_CALLS {
        let value = rng.between(call.low, call.high);
        assert_eq!(value, call.expected);
        assert!(value >= call.low && value <= call.high);
        assert_eq!(rng.draws(), call.cumulative_draws);
    }
}

#[test]
fn adapter_float_helpers_match_reference_bits() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut rng = LemireStreamRng::from_raw_state(scheme, F64_INITIAL);
    for (index, &expected) in F64_BITS.iter().enumerate() {
        let value = rng.next_f64();
        assert!((0.0..1.0).contains(&value));
        assert_eq!(value.to_bits(), expected, "next_f64 index {index}");
        assert_eq!(rng.draws(), index as u64 + 1);
    }

    let scheme_b = StreamScheme::new(SYNTH_B_VERSION);
    let mut unit = ModuloStreamRng::from_raw_state(scheme_b, UNIT_INITIAL);
    for (index, &expected) in UNIT_BITS.iter().enumerate() {
        let value = unit.next_unit();
        assert!((0.0..1.0).contains(&value));
        assert_eq!(value.to_bits(), expected, "next_unit index {index}");
        assert_eq!(unit.draws(), index as u64 + 1);
    }
}

#[test]
fn lemire_adapter_chance_matches_reference() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut rng = LemireStreamRng::from_raw_state(scheme, LEMIRE_CHANCE_INITIAL);
    for call in &LEMIRE_CHANCE_CALLS {
        assert_eq!(rng.chance(call.num, call.den), call.expected);
        assert_eq!(rng.draws(), call.cumulative_draws);
    }
}

#[test]
fn lemire_adapter_chance_f64_matches_reference() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut rng = LemireStreamRng::from_raw_state(scheme, LEMIRE_CHANCE_F64_INITIAL);
    for call in &LEMIRE_CHANCE_F64_CALLS {
        let probability = f64::from_bits(call.bits);
        assert_eq!(rng.chance_f64(probability), call.expected);
        assert_eq!(rng.draws(), call.cumulative_draws);
    }
}

#[test]
fn lemire_adapter_shuffle_matches_reference() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut rng = LemireStreamRng::from_raw_state(scheme, SHUFFLE_INITIAL);
    for case in &SHUFFLE_CASES {
        let mut items: Vec<u32> = (0..case.len as u32).collect();
        rng.shuffle(&mut items);
        assert_eq!(items.as_slice(), case.expected);
        assert_eq!(rng.draws(), case.cumulative_draws);
    }
}

#[test]
fn modulo_adapter_chance_matches_reference() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    let mut rng = ModuloStreamRng::from_raw_state(scheme, MODULO_CHANCE_INITIAL);
    for call in &MODULO_CHANCE_CALLS {
        assert_eq!(rng.chance(call.num, call.den), call.expected);
        assert_eq!(rng.draws(), call.cumulative_draws);
    }
}

#[test]
fn adapters_are_deterministic_and_scheme_separated() {
    let a = StreamScheme::new(SYNTH_A_VERSION);
    let b = StreamScheme::new(SYNTH_B_VERSION);
    let mut first = LemireStreamRng::for_stream(a, 42, 7);
    let mut second = LemireStreamRng::for_stream(a, 42, 7);
    let mut other_stream = LemireStreamRng::for_stream(a, 42, 8);
    let mut other_scheme = ModuloStreamRng::for_stream(b, 42, 7);
    let first_draws: Vec<u64> = (0..100).map(|_| first.next_u64()).collect();
    let second_draws: Vec<u64> = (0..100).map(|_| second.next_u64()).collect();
    let other_stream_draws: Vec<u64> = (0..100).map(|_| other_stream.next_u64()).collect();
    let other_scheme_draws: Vec<u64> = (0..100).map(|_| other_scheme.next_u64()).collect();
    assert_eq!(first_draws, second_draws);
    assert_ne!(first_draws, other_stream_draws);
    assert_ne!(first_draws, other_scheme_draws);
}

#[test]
#[should_panic(expected = "below bound must be positive")]
fn lemire_below_zero_panics() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut rng = LemireStreamRng::from_raw_state(scheme, 0);
    let _ = rng.below(0);
}

#[test]
#[should_panic(expected = "gen_below bound must be positive")]
fn modulo_gen_below_zero_panics() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    let mut rng = ModuloStreamRng::from_raw_state(scheme, 0);
    let _ = rng.gen_below(0);
}

#[test]
#[should_panic(expected = "range too large")]
fn lemire_range_i64_full_width_panics() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut rng = LemireStreamRng::from_raw_state(scheme, 0);
    let _ = rng.range_i64(i64::MIN, i64::MAX);
}

#[test]
#[should_panic(expected = "between span overflows u64")]
fn modulo_between_full_width_panics() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    let mut rng = ModuloStreamRng::from_raw_state(scheme, 0);
    let _ = rng.between(0, u64::MAX);
}

#[test]
#[should_panic(expected = "range_i64 bounds must be ordered")]
fn lemire_range_i64_rejects_unordered_bounds() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut rng = LemireStreamRng::from_raw_state(scheme, 0);
    let _ = rng.range_i64(1, 0);
}

#[test]
#[should_panic(expected = "between bounds must be ordered")]
fn modulo_between_rejects_unordered_bounds() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    let mut rng = ModuloStreamRng::from_raw_state(scheme, 0);
    let _ = rng.between(1, 0);
}

#[test]
#[should_panic(expected = "chance denominator must be positive")]
fn modulo_chance_rejects_zero_denominator() {
    let scheme = StreamScheme::new(SYNTH_B_VERSION);
    let mut rng = ModuloStreamRng::from_raw_state(scheme, 0);
    let _ = rng.chance(0, 0);
}

#[test]
#[should_panic(expected = "chance numerator must not exceed denominator")]
fn lemire_chance_rejects_num_above_den() {
    let scheme = StreamScheme::new(SYNTH_A_VERSION);
    let mut rng = LemireStreamRng::from_raw_state(scheme, 0);
    let _ = rng.chance(2, 1);
}
