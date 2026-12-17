import type { EngineCatalog, EngineCatalogModel } from '../../backend/src/local/engine-runtime.js';

function singleGguf(
  id: string,
  about: string,
  repo: string,
  revision: string,
  createdAt: string,
  path: string,
  size: number,
  sha256: string,
): EngineCatalogModel {
  return {
    id,
    about,
    repo,
    revision,
    createdAt,
    files: [{ path, size, sha256 }],
    downloadBytes: size,
    requires: ['nvidia'],
    vendor: false,
  };
}

// Qwen4 is delivered by Unsloth as two-file pairs: a `...-00001-of-00002.gguf`
// main shard plus an IQ4_NL PLE table. The pinned qwen35 loader (`gg_parse_ple_mem`)
// accepts only IQ4_NL (GGML type 20) for `per_layer_token_embd.weight`, so a
// larger quant's own Q5_1/Q8_0 PLE sidecar cannot be used; those pairs point at
// the repository's canonical IQ4_NL shard in UD-IQ4_XS instead.
const QWEN4_REPO = 'unsloth/Qwen4-35B-A3B-GGUF';
const QWEN4_REVISION = '3260a77d6f04ad2a5b227b1915b6a1d148140fad';
const QWEN4_CREATED_AT = '2026-12-03T04:11:31.000Z';
const QWEN4_PLE_SIZE = 11520258240;
const QWEN4_PLE_SHA256 = '419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4';

function qwen4Pair(
  id: string,
  quant: string,
  about: string,
  mainBytes: number,
  mainSha256: string,
  pleDir: string = quant,
): EngineCatalogModel {
  const prefix = `Qwen4-35B-A3B-${quant}`;
  const main = `${quant}/${prefix}-00001-of-00002.gguf`;
  const ple = `${pleDir}/Qwen4-35B-A3B-${pleDir}-00002-of-00002.gguf`;
  return {
    id,
    about,
    repo: QWEN4_REPO,
    revision: QWEN4_REVISION,
    createdAt: QWEN4_CREATED_AT,
    files: [
      { path: main, size: mainBytes, sha256: mainSha256 },
      { path: ple, size: QWEN4_PLE_SIZE, sha256: QWEN4_PLE_SHA256, role: 'ple' },
    ],
    anchor: main,
    downloadBytes: mainBytes + QWEN4_PLE_SIZE,
    requires: ['nvidia'],
    vendor: false,
  };
}

// Immutable Hub revisions and file digests verified against Hugging Face API (2026-12-16).
// Bumping the version string changes the seed fingerprint and discards any
// persisted catalog snapshot whose rows were discovered under an older filter
// (e.g. Llama 3.2 1B rows the loader cannot run).
const SEED_CATALOG: EngineCatalog = {
  version: 'official-sass-2026-12-17-r7',
  families: [
    {
      id: 'qwen4',
      title: 'Qwen4',
      by: 'Qwen / Unsloth GGUF',
      about: 'Flagship Qwen4-35B-A3B MoE loaded by the official qwen35 SASS backend across Unsloth two-file pairs. Every size pins a main shard plus a verified IQ4_NL (type 20) PLE table (11.5 GB) the engine reads via --ple-gguf; larger quants reuse the repository’s UD-IQ4_XS IQ4_NL table because the pinned loader rejects their Q5_1/Q8_0 sidecars.',
      tags: ['chat', 'reasoning'],
      architectures: ['qwen4exp'],
      layout: { kind: 'gguf-inplace', arch: 'qwen4exp' },
      models: [
        qwen4Pair('35B-A3B-UD-IQ4_XS', 'UD-IQ4_XS',
          'Official-flagship Qwen4 35B-A3B MoE: UD-IQ4_XS main shard + matching IQ4_NL PLE table (32.0 GB total, 24 GB+ VRAM)',
          20516282464, '9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832'),
        qwen4Pair('35B-A3B-UD-Q8_K_XL', 'UD-Q8_K_XL',
          'Qwen4 35B-A3B MoE: UD-Q8_K_XL main shard + IQ4_NL PLE table (52.1 GB total)',
          40530169952, '30782cc438e6bf541166a1794252426276413fcb038ad1acd742ebc543011ee8', 'UD-IQ4_XS'),
        qwen4Pair('35B-A3B-Q8_0', 'Q8_0',
          'Qwen4 35B-A3B MoE: Q8_0 main shard + IQ4_NL PLE table (49.8 GB total)',
          38232743776, '6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04', 'UD-IQ4_XS'),
        qwen4Pair('35B-A3B-UD-Q6_K_XL', 'UD-Q6_K_XL',
          'Qwen4 35B-A3B MoE: UD-Q6_K_XL main shard + IQ4_NL PLE table (42.0 GB total)',
          30450999392, '106ea147064cf7844dd3c078c294542cdf71280bb71cd9fed33a3cfebbf41f33', 'UD-IQ4_XS'),
        qwen4Pair('35B-A3B-UD-Q6_K', 'UD-Q6_K',
          'Qwen4 35B-A3B MoE: UD-Q6_K main shard + IQ4_NL PLE table (40.7 GB total)',
          29186981984, '7a514ffeccea084e8e3713aac9b63f0df1d14c39b2aa806b845ae2645d4d550a', 'UD-IQ4_XS'),
        qwen4Pair('35B-A3B-UD-Q5_K_XL', 'UD-Q5_K_XL',
          'Qwen4 35B-A3B MoE: UD-Q5_K_XL main shard + IQ4_NL PLE table (39.4 GB total)',
          27838636640, '22db74d363c3e30d1c5d6aee2a73cecbf845cb4d072119bafe2b942cd26639a3', 'UD-IQ4_XS'),
        qwen4Pair('35B-A3B-UD-Q5_K_M', 'UD-Q5_K_M',
          'Qwen4 35B-A3B MoE: UD-Q5_K_M main shard + IQ4_NL PLE table (38.5 GB total)',
          27017822816, 'c771c1adb2327a9948a272853e727b2e416a2e8f05b1f2dd4dfc73a9cb05db5d', 'UD-IQ4_XS'),
        qwen4Pair('35B-A3B-UD-Q5_K_S', 'UD-Q5_K_S',
          'Qwen4 35B-A3B MoE: UD-Q5_K_S main shard + IQ4_NL PLE table (37.4 GB total)',
          25898205792, 'e65c5fe755ffb60147fd533a185d310a0a25d09237537dd8081a0d8595401f46', 'UD-IQ4_XS'),
        qwen4Pair('35B-A3B-UD-Q4_K_M', 'UD-Q4_K_M',
          'Qwen4 35B-A3B MoE: UD-Q4_K_M main shard + matching IQ4_NL PLE table (35.2 GB total)',
          23664328800, 'd37d19099ff3c2eebc58c0bea9e0919fb4a1a4697d61e6081660762489b5f433'),
      ],
    },
    {
      id: 'qwen36',
      title: 'Qwen3.6',
      by: 'Qwen / Unsloth GGUF',
      about: 'Qwen3.6-35B-A3B hybrid DeltaNet + MoE single-file GGUFs (embedding 2048, 40 layers, head_dim 256) loaded by the official qwen35 SASS backend. Only K-quants whose tensor types pass the host gemv whitelist are listed; Qwen3.6-27B declares embedding_length 5120 and is rejected by the pinned loader.',
      tags: ['chat', 'reasoning'],
      architectures: ['qwen35moe'],
      layout: { kind: 'gguf-inplace', arch: 'qwen35moe' },
      models: [
        singleGguf('35B-A3B-UD-Q4_K_S', 'Qwen3.6 35B-A3B hybrid MoE, UD-Q4_K_S', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-UD-Q4_K_S.gguf', 20893015008, 'a8138f183e3993f12cdc23afd2babb8cdb084e64088ce4a256d49101d47b949c'),
        singleGguf('35B-A3B-UD-Q4_K_M', 'Qwen3.6 35B-A3B hybrid MoE, UD-Q4_K_M', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-UD-Q4_K_M.gguf', 22134528992, 'ac0e2c1189e055faa36eff361580e79c5bd6f8e76bffb4ce547f167d53e31a61'),
        singleGguf('35B-A3B-UD-Q4_K_XL', 'Qwen3.6 35B-A3B hybrid MoE, UD-Q4_K_XL', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf', 22360456160, '707a55a8a4397ecde44de0c499d3e68c1ad1d240d1da65826b4949d1043f4450'),
        singleGguf('35B-A3B-UD-Q5_K_S', 'Qwen3.6 35B-A3B hybrid MoE, UD-Q5_K_S', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-UD-Q5_K_S.gguf', 24942050272, '31d886cbd8c3db2e66f4366cbfed93389cb982bdced1caa37262befdb34f5715'),
        singleGguf('35B-A3B-UD-Q5_K_M', 'Qwen3.6 35B-A3B hybrid MoE, UD-Q5_K_M', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-UD-Q5_K_M.gguf', 26456194016, 'c13ce26253ea334df472bd8fbd2d6da66d8a41195c17f6fcbf44c4d20ece0932'),
        singleGguf('35B-A3B-UD-Q5_K_XL', 'Qwen3.6 35B-A3B hybrid MoE, UD-Q5_K_XL', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-UD-Q5_K_XL.gguf', 26592508896, '25233af7642e3a91bd52cc4aeefdbd4a117479088e06cf1aea5b6bedb443c506'),
        singleGguf('35B-A3B-UD-Q6_K', 'Qwen3.6 35B-A3B hybrid MoE, UD-Q6_K', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-UD-Q6_K.gguf', 29308320736, '4fe53b148b46f9b88830e2a3055c5b15c3a4d1e3ddc9a1384a108d8b9d59f043'),
        singleGguf('35B-A3B-UD-Q6_K_XL', 'Qwen3.6 35B-A3B hybrid MoE, UD-Q6_K_XL', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-UD-Q6_K_XL.gguf', 31843777504, 'f6b6c6d5cfa6f00d964eeb7add28eb14ce7481734d506b90681007678cd2c484'),
        singleGguf('35B-A3B-Q8_0', 'Qwen3.6 35B-A3B hybrid MoE, Q8_0', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-Q8_0.gguf', 36903140320, 'd1a395809f65a43a13ad119eb4e7acdef1ac6d68120f39902c8ab96e72794a59'),
        singleGguf('35B-A3B-UD-Q8_K_XL', 'Qwen3.6 35B-A3B hybrid MoE, UD-Q8_K_XL', 'unsloth/Qwen3.6-35B-A3B-GGUF', 'a483e9e6cbd595906af30beda3187c2663a1118c', '2026-04-16T04:31:31.000Z', 'Qwen3.6-35B-A3B-UD-Q8_K_XL.gguf', 38451182560, 'b762215c5f507f4865df4ac3d1afa803828afa41e05ecac3fac431a67bbd88e8'),
      ],
    },
    {
      id: 'qwen35',
      title: 'Qwen3.5',
      by: 'Qwen / Unsloth GGUF',
      about: 'Hybrid DeltaNet + MoE Qwen3.5 single-file GGUFs loaded by the official qwen35 SASS backend (text inference only).',
      tags: ['chat', 'reasoning'],
      architectures: ['qwen35', 'qwen35moe'],
      layout: { kind: 'gguf-inplace', arch: 'qwen35' },
      models: [
        singleGguf('35B-A3B-Q4_K_M', 'Flagship sparse MoE Qwen3.5, Q4_K_M (24 GB+ VRAM)', 'unsloth/Qwen3.5-35B-A3B-GGUF', 'bc014a17be43adabd7066b7a86075ff935c6a4e2', '2026-02-24T14:48:31.000Z', 'Qwen3.5-35B-A3B-Q4_K_M.gguf', 22016023168, '3b46d1066bc91cc2d613e3bc22ce691dd77e6f0d33c9060690d24ce6de494375'),
        singleGguf('9B-Q8_0', 'Single-GPU hybrid Qwen3.5, Q8_0', 'unsloth/Qwen3.5-9B-GGUF', '3885219b6810b007914f3a7950a8d1b469d598a5', '2026-02-28T14:04:29.000Z', 'Qwen3.5-9B-Q8_0.gguf', 9527502048, '809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4'),
        singleGguf('9B-Q4_K_M', 'Single-GPU hybrid Qwen3.5, Q4_K_M', 'unsloth/Qwen3.5-9B-GGUF', '3885219b6810b007914f3a7950a8d1b469d598a5', '2026-02-28T14:04:29.000Z', 'Qwen3.5-9B-Q4_K_M.gguf', 5680522464, '03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8'),
        singleGguf('4B-Q8_0', 'Mid-size dense hybrid Qwen3.5, Q8_0', 'unsloth/Qwen3.5-4B-GGUF', 'e87f176479d0855a907a41277aca2f8ee7a09523', '2026-03-02T05:46:32.000Z', 'Qwen3.5-4B-Q8_0.gguf', 4482403488, '10cc391b403021dd11c614679d2fd92f611c3681d29e29651b717316965d61e1'),
        singleGguf('4B-Q4_K_M', 'Mid-size dense hybrid Qwen3.5, Q4_K_M', 'unsloth/Qwen3.5-4B-GGUF', 'e87f176479d0855a907a41277aca2f8ee7a09523', '2026-03-02T05:46:32.000Z', 'Qwen3.5-4B-Q4_K_M.gguf', 2740937888, '00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4'),
        singleGguf('2B-Q8_0', 'Small dense hybrid Qwen3.5, Q8_0', 'unsloth/Qwen3.5-2B-GGUF', 'f6d5376be1edb4d416d56da11e5397a961aca8ae', '2026-02-28T14:04:40.000Z', 'Qwen3.5-2B-Q8_0.gguf', 2012012800, '1b04acba824817554f4ce23639bc8495ff70453b8fcb047900c731521021f2c1'),
        singleGguf('0.8B-Q8_0', 'Compact dense hybrid Qwen3.5, Q8_0', 'unsloth/Qwen3.5-0.8B-GGUF', '6ab461498e2023f6e3c1baea90a8f0fe38ab64d0', '2026-03-01T14:38:35.000Z', 'Qwen3.5-0.8B-Q8_0.gguf', 811843840, '0ad885ffd4bb022fc4f0d33a3308fa108ef8613159d3b3a67e23abca056b7a6c'),
      ],
    },
    {
      id: 'qwen3moe',
      title: 'Qwen3 MoE',
      by: 'Qwen',
      about: 'Classic Qwen3 Mixture-of-Experts single-file GGUFs served by the official multi-arch SASS backend.',
      tags: ['chat', 'reasoning'],
      architectures: ['qwen3moe'],
      layout: { kind: 'gguf-inplace', arch: 'qwen3moe' },
      models: [
        singleGguf('Coder-30B-A3B-Q4_K_M', 'Qwen3-Coder 30B-A3B Instruct, Q4_K_M', 'unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF', 'b17cb02dd882d5b6ab62fc777ad2995f19668350', '2025-07-31T10:27:38.000Z', 'Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf', 18556689568, 'fadc3e5f8d42bf7e894a785b05082e47daee4df26680389817e2093056f088ad'),
        singleGguf('30B-A3B-2507-Q4_K_M', 'Qwen3 30B-A3B Instruct 2507, Q4_K_M', 'unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF', 'eea7b2be5805a5f151f8847ede8e5f9a9284bf77', '2025-07-29T10:05:12.000Z', 'Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf', 18556686752, '6c997b8af17debdfb01d890214400ccbab00db6acc0ba8da5de1cc906c4774d0'),
        singleGguf('30B-A3B-Q4_K_M', 'Sparse MoE Qwen3-30B-A3B, Q4_K_M (24 GB+ VRAM)', 'Qwen/Qwen3-30B-A3B-GGUF', 'e4d4bafdfb96a411a163846265362aceb0b9c63a', '2025-05-05T08:38:52.000Z', 'Qwen3-30B-A3B-Q4_K_M.gguf', 18556685824, '0d003f6662faee786ed5da3e31b29c978de5ae5d275c8794c606a7f3c01aa8f5'),
      ],
    },
    {
      id: 'qwen3',
      title: 'Qwen3',
      by: 'Qwen',
      about: 'Dense Qwen3 single-file GGUFs loaded directly by the official asm-llm-gpu SASS backend.',
      tags: ['chat', 'reasoning'],
      architectures: ['qwen3'],
      layout: { kind: 'gguf-inplace', arch: 'qwen3' },
      models: [
        singleGguf('32B-Q4_K_M', 'Large dense Qwen3, Q4_K_M (24 GB+ VRAM)', 'Qwen/Qwen3-32B-GGUF', '938a7432affaec9157f883a87164e2646ae17555', '2025-05-01T10:23:45.000Z', 'Qwen3-32B-Q4_K_M.gguf', 19762149024, 'efd971561896866f0e910cce52761ca77b1b138090c7f15fe284676d57d1f689'),
        singleGguf('14B-Q8_0', 'Dense Qwen3, Q8_0', 'Qwen/Qwen3-14B-GGUF', '530227a7d994db8eca5ab5ced2fb692b614357fd', '2025-05-01T10:25:24.000Z', 'Qwen3-14B-Q8_0.gguf', 15698533728, 'a0dfe649137410b7d82f06a209240508e218f32f5b6fd81b69d6932160cfcd9d'),
        singleGguf('14B-Q4_K_M', 'Dense Qwen3, Q4_K_M', 'Qwen/Qwen3-14B-GGUF', '530227a7d994db8eca5ab5ced2fb692b614357fd', '2025-05-01T10:25:24.000Z', 'Qwen3-14B-Q4_K_M.gguf', 9001752960, '500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0'),
        singleGguf('8B-Q8_0', 'Dense Qwen3, Q8_0', 'Qwen/Qwen3-8B-GGUF', '7c41481f57cb95916b40956ab2f0b139b296d974', '2025-05-03T06:33:59.000Z', 'Qwen3-8B-Q8_0.gguf', 8709518112, '408b955510e196121c1c375201744783b5c9a43c7956d73fc78df54c66e883d6'),
        singleGguf('8B-Q4_K_M', 'Dense Qwen3, Q4_K_M', 'Qwen/Qwen3-8B-GGUF', '7c41481f57cb95916b40956ab2f0b139b296d974', '2025-05-03T06:33:59.000Z', 'Qwen3-8B-Q4_K_M.gguf', 5027783488, 'd98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785'),
        singleGguf('4B-Q8_0', 'Mid-size dense Qwen3, Q8_0', 'Qwen/Qwen3-4B-GGUF', 'bc640142c66e1fdd12af0bd68f40445458f3869b', '2025-05-05T08:48:20.000Z', 'Qwen3-4B-Q8_0.gguf', 4280404704, '8c2f07f26af9747e41988551106f149b03eb9b5cb6df636027b6bf6278473300'),
        singleGguf('4B-Q4_K_M', 'Mid-size dense Qwen3, Q4_K_M', 'Qwen/Qwen3-4B-GGUF', 'bc640142c66e1fdd12af0bd68f40445458f3869b', '2025-05-05T08:48:20.000Z', 'Qwen3-4B-Q4_K_M.gguf', 2497280256, '7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5'),
        singleGguf('1.7B-Q8_0', 'Lightweight dense Qwen3, Q8_0', 'Qwen/Qwen3-1.7B-GGUF', '90862c4b9d2787eaed51d12237eafdfe7c5f6077', '2025-05-05T09:14:36.000Z', 'Qwen3-1.7B-Q8_0.gguf', 1834426016, '061b54daade076b5d3362dac252678d17da8c68f07560be70818cace6590cb1a'),
        singleGguf('0.6B-Q8_0', 'Compact dense Qwen3, Q8_0', 'Qwen/Qwen3-0.6B-GGUF', '23749fefcc72300e3a2ad315e1317431b06b590a', '2025-05-05T09:16:31.000Z', 'Qwen3-0.6B-Q8_0.gguf', 639446688, '9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031'),
      ],
    },
    {
      id: 'deepseek-r1-qwen',
      title: 'DeepSeek-R1 Distill (Qwen)',
      by: 'DeepSeek / Bartowski GGUF',
      about: 'DeepSeek-R1 Qwen-distilled reasoning models (qwen2 architecture) served by the official multi-arch SASS backend.',
      tags: ['reasoning', 'chat'],
      architectures: ['qwen2'],
      layout: { kind: 'gguf-inplace', arch: 'qwen2' },
      models: [
        singleGguf('32B-Q4_K_M', 'DeepSeek-R1 Distill Qwen 32B, Q4_K_M (24 GB+ VRAM)', 'bartowski/DeepSeek-R1-Distill-Qwen-32B-GGUF', '1dc8cf9ffa5dd333057ea1b09ccf4772d8726dec', '2025-01-20T14:02:00.000Z', 'DeepSeek-R1-Distill-Qwen-32B-Q4_K_M.gguf', 19851335840, 'bed9b0f551f5b95bf9da5888a48f0f87c37ad6b72519c4cbd775f54ac0b9fc62'),
        singleGguf('14B-Q4_K_M', 'DeepSeek-R1 Distill Qwen 14B, Q4_K_M', 'bartowski/DeepSeek-R1-Distill-Qwen-14B-GGUF', '9f5d77d401799416e0702290a691038b44012e0c', '2025-01-20T14:53:41.000Z', 'DeepSeek-R1-Distill-Qwen-14B-Q4_K_M.gguf', 8988110240, '0b319bd0572f2730bfe11cc751defe82045fad5085b4e60591ac2cd2d9633181'),
        singleGguf('7B-Q4_K_M', 'DeepSeek-R1 Distill Qwen 7B, Q4_K_M', 'bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF', '361004151d4f4f6b446dc5e6d46fbf4422a80d5f', '2025-01-20T14:53:04.000Z', 'DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf', 4683073504, '731ece8d06dc7eda6f6572997feb9ee1258db0784827e642909d9b565641937b'),
      ],
    },
    {
      id: 'deepseek-r1-llama',
      title: 'DeepSeek-R1 Distill (Llama)',
      by: 'DeepSeek / Bartowski GGUF',
      about: 'DeepSeek-R1 Llama-distilled reasoning models (llama architecture) served by the official multi-arch SASS backend.',
      tags: ['reasoning', 'chat'],
      architectures: ['llama'],
      layout: { kind: 'gguf-inplace', arch: 'llama' },
      models: [
        singleGguf('8B-Q8_0', 'DeepSeek-R1 Distill Llama 8B, Q8_0', 'bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF', '935d400c2ed1a29cc2a1045df25ec7998fb4dfe4', '2025-01-20T14:52:51.000Z', 'DeepSeek-R1-Distill-Llama-8B-Q8_0.gguf', 8540773216, 'f22cd382e5829e82ad034887aa58fbadb929546191828a6a16a444a83089080e'),
        singleGguf('8B-Q4_K_M', 'DeepSeek-R1 Distill Llama 8B, Q4_K_M', 'bartowski/DeepSeek-R1-Distill-Llama-8B-GGUF', '935d400c2ed1a29cc2a1045df25ec7998fb4dfe4', '2025-01-20T14:52:51.000Z', 'DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf', 4920736608, '87bcba20b4846d8dadf753d3ff48f9285d131fc95e3e0e7e934d4f20bc896f5d'),
      ],
    },
    {
      id: 'qwen2',
      title: 'Qwen2.5',
      by: 'Qwen / Bartowski GGUF',
      about: 'Qwen2.5 and Qwen2.5-Coder single-file GGUFs served by the official multi-arch SASS backend.',
      tags: ['chat', 'code'],
      architectures: ['qwen2'],
      layout: { kind: 'gguf-inplace', arch: 'qwen2' },
      models: [
        singleGguf('2.5-32B-Q4_K_M', 'Qwen2.5 32B Instruct, Q4_K_M (24 GB+ VRAM)', 'bartowski/Qwen2.5-32B-Instruct-GGUF', '2116cbb385b8ce3a4d28cf3bf1cd2039a55821a6', '2024-09-17T16:03:26.000Z', 'Qwen2.5-32B-Instruct-Q4_K_M.gguf', 19851336576, '2e5f6daea180dbc59f65a40641e94d3973b5dbaa32b3c0acf54647fa874e519e'),
        singleGguf('2.5-14B-Q4_K_M', 'Qwen2.5 14B Instruct, Q4_K_M', 'bartowski/Qwen2.5-14B-Instruct-GGUF', '05244aa5d871c661c80082a15d3bce44714d068d', '2024-09-17T19:29:04.000Z', 'Qwen2.5-14B-Instruct-Q4_K_M.gguf', 8988110976, 'e47ad95dad6ff848b431053b375adb5d39321290ea2c638682577dafca87c008'),
        singleGguf('2.5-Coder-7B-Q4_K_M', 'Qwen2.5 Coder 7B Instruct, Q4_K_M', 'Qwen/Qwen2.5-Coder-7B-Instruct-GGUF', '13fb94bfda8c8cf22497dc57b78f391a9acb426a', '2024-09-18T11:40:39.000Z', 'qwen2.5-coder-7b-instruct-q4_k_m.gguf', 4683073536, '509287f78cb4d4cf6b3843734733b914b2c158e43e22a7f4bf5e963800894d3c'),
        singleGguf('2.5-7B-Q8_0', 'Qwen2.5 7B Instruct, Q8_0', 'bartowski/Qwen2.5-7B-Instruct-GGUF', '8911e8a47f92bac19d6f5c64a2e2095bd2f7d031', '2024-09-16T14:13:33.000Z', 'Qwen2.5-7B-Instruct-Q8_0.gguf', 8098525888, '9c6a6e61664446321d9c0dd7ee28a0d03914277609e21bc0e1fce4abe780ce1b'),
        singleGguf('2.5-7B-Q4_K_M', 'Qwen2.5 7B Instruct, Q4_K_M', 'bartowski/Qwen2.5-7B-Instruct-GGUF', '8911e8a47f92bac19d6f5c64a2e2095bd2f7d031', '2024-09-16T14:13:33.000Z', 'Qwen2.5-7B-Instruct-Q4_K_M.gguf', 4683074240, '65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423'),
      ],
    },
    {
      id: 'llama',
      title: 'Llama 3',
      by: 'Meta / Bartowski GGUF',
      about: 'Llama 3.1 / 3.2 single-file GGUFs served by the official multi-arch SASS backend.',
      tags: ['chat'],
      architectures: ['llama'],
      layout: { kind: 'gguf-inplace', arch: 'llama' },
      models: [
        singleGguf('3.1-8B-Q8_0', 'Llama 3.1 8B Instruct, Q8_0', 'bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 'bf5b95e96dac0462e2a09145ec66cae9a3f12067', '2024-07-23T15:36:34.000Z', 'Meta-Llama-3.1-8B-Instruct-Q8_0.gguf', 8540775840, '9da71c45c90a821809821244d4971e5e5dfad7eb091f0b8ff0546392393b6283'),
        singleGguf('3.1-8B-Q4_K_M', 'Llama 3.1 8B Instruct, Q4_K_M', 'bartowski/Meta-Llama-3.1-8B-Instruct-GGUF', 'bf5b95e96dac0462e2a09145ec66cae9a3f12067', '2024-07-23T15:36:34.000Z', 'Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf', 4920739232, '7b064f5842bf9532c91456deda288a1b672397a54fa729aa665952863033557c'),
        singleGguf('3.2-3B-Q8_0', 'Llama 3.2 3B Instruct, Q8_0', 'bartowski/Llama-3.2-3B-Instruct-GGUF', '5ab33fa94d1d04e903623ae72c95d1696f09f9e8', '2024-09-25T18:35:33.000Z', 'Llama-3.2-3B-Instruct-Q8_0.gguf', 3421899296, 'b5607b5090a8280063fff2d706bb3408ca6542341b06aab39c3eca0a28575921'),
        singleGguf('3.2-3B-Q4_K_M', 'Llama 3.2 3B Instruct, Q4_K_M', 'bartowski/Llama-3.2-3B-Instruct-GGUF', '5ab33fa94d1d04e903623ae72c95d1696f09f9e8', '2024-09-25T18:35:33.000Z', 'Llama-3.2-3B-Instruct-Q4_K_M.gguf', 2019377696, '6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff'),
      ],
    },
  ],
};

/** One model card's quant sizes are ordered by total download size, smallest
 *  first (ties resolved by id for a stable order). */
export function compareCatalogModelsAsc(a: EngineCatalogModel, b: EngineCatalogModel): number {
  return a.downloadBytes - b.downloadBytes || a.id.localeCompare(b.id);
}

/** Parameter scale parsed from a catalog model id (`35B-A3B` → 35, `0.8B` → 0.8). */
export function catalogParamBillions(id: string): number {
  const match = id.match(/(\d+(?:\.\d+)?)B/i);
  return match ? Number(match[1]) : 0;
}

/** Model-card priority: more advanced models lead. Within a family, order by
 *  parameter scale descending, then newest release (createdAt descending),
 *  then repo id. Family order itself is the seed declaration order. */
export function compareCatalogModelCards(a: EngineCatalogModel, b: EngineCatalogModel): number {
  return catalogParamBillions(b.id) - catalogParamBillions(a.id)
    || (b.createdAt ?? '').localeCompare(a.createdAt ?? '')
    || a.repo.localeCompare(b.repo);
}

/** Emit rows in the model market's display order: one card per repository,
 *  cards most-advanced-first, and quant sizes ascending inside each card. */
export function sortCatalogModels(models: EngineCatalogModel[]): EngineCatalogModel[] {
  const byRepo = new Map<string, EngineCatalogModel[]>();
  for (const model of models) {
    const rows = byRepo.get(model.repo);
    if (rows) rows.push(model);
    else byRepo.set(model.repo, [model]);
  }
  return [...byRepo.values()]
    .sort((a, b) => compareCatalogModelCards(a[0], b[0]))
    .flatMap((rows) => rows.sort(compareCatalogModelsAsc));
}

export const CATALOG: EngineCatalog = {
  ...SEED_CATALOG,
  families: SEED_CATALOG.families.map((family) => ({
    ...family,
    models: sortCatalogModels(family.models),
  })),
};
