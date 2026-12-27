/* Exact zero-dependency OpenAI CLIP BPE Tokenizer + ZH->EN visual prompt translator for browser SDXS-512 WebGPU. */
(function (root) {
  function bytesToUnicode() {
    const bs = [];
    for (let i = 33; i <= 126; i++) bs.push(i);
    for (let i = 161; i <= 172; i++) bs.push(i);
    for (let i = 174; i <= 255; i++) bs.push(i);
    const cs = bs.slice();
    let n = 0;
    for (let b = 0; b < 256; b++) {
      if (!bs.includes(b)) {
        bs.push(b);
        cs.push(256 + n);
        n++;
      }
    }
    const map = {};
    for (let i = 0; i < bs.length; i++) map[bs[i]] = String.fromCharCode(cs[i]);
    return map;
  }

  function getPairs(word) {
    const pairs = new Set();
    for (let i = 0; i < word.length - 1; i++) pairs.add(word[i] + "\0" + word[i + 1]);
    return pairs;
  }

  class ClipTokenizer {
    constructor(vocabObj, mergesText) {
      this.encoder = vocabObj;
      this.byteEncoder = bytesToUnicode();
      this.bpeRanks = new Map();
      const lines = mergesText.split(/\r?\n/);
      // OpenAI CLIP merges.txt: line 0 is header "#version: 0.2", merges are lines 1..(49152-256-2)
      let rank = 0;
      for (let i = 1; i < lines.length; i++) {
        const line = lines[i].trim();
        if (!line) continue;
        const parts = line.split(" ");
        if (parts.length === 2) {
          this.bpeRanks.set(parts[0] + "\0" + parts[1], rank++);
        }
      }
      this.cache = new Map([
        ["<|startoftext|>", "<|startoftext|>"],
        ["<|endoftext|>", "<|endoftext|>"],
      ]);
      this.bosId = this.encoder["<|startoftext|>"] ?? 49406;
      this.eosId = this.encoder["<|endoftext|>"] ?? 49407;
      this.pat = /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/gu;
      this.utf8 = new TextEncoder();
    }

    bpe(token) {
      if (this.cache.has(token)) return this.cache.get(token);
      let word = Array.from(token);
      word[word.length - 1] = word[word.length - 1] + "</w>";
      let pairs = getPairs(word);
      if (pairs.size === 0) return token + "</w>";
      while (true) {
        let bestPair = null;
        let bestRank = Infinity;
        for (const p of pairs) {
          const r = this.bpeRanks.get(p);
          if (r !== undefined && r < bestRank) {
            bestRank = r;
            bestPair = p;
          }
        }
        if (bestPair === null) break;
        const [first, second] = bestPair.split("\0");
        const nextWord = [];
        let i = 0;
        while (i < word.length) {
          const j = word.indexOf(first, i);
          if (j === -1) {
            for (let k = i; k < word.length; k++) nextWord.push(word[k]);
            break;
          }
          for (let k = i; k < j; k++) nextWord.push(word[k]);
          if (word[j] === first && j < word.length - 1 && word[j + 1] === second) {
            nextWord.push(first + second);
            i = j + 2;
          } else {
            nextWord.push(word[j]);
            i = j + 1;
          }
        }
        word = nextWord;
        if (word.length === 1) break;
        pairs = getPairs(word);
      }
      const res = word.join(" ");
      this.cache.set(token, res);
      return res;
    }

    encode77(text) {
      const clean = (text || "").replace(/\s+/g, " ").trim().toLowerCase();
      const ids = [this.bosId];
      const matches = clean.match(this.pat) || [];
      for (const tok of matches) {
        const bytes = this.utf8.encode(tok);
        let mapped = "";
        for (let i = 0; i < bytes.length; i++) mapped += this.byteEncoder[bytes[i]];
        const bpeTokens = this.bpe(mapped).split(" ");
        for (const bt of bpeTokens) {
          const id = this.encoder[bt];
          if (id !== undefined) ids.push(id);
          if (ids.length >= 76) break;
        }
        if (ids.length >= 76) break;
      }
      ids.push(this.eosId);
      const out = new Int32Array(77);
      for (let i = 0; i < 77; i++) out[i] = i < ids.length ? ids[i] : this.eosId;
      return out;
    }
  }

  /* Rich Chinese -> English visual phrase translator (ordered longest-first for clean matching) */
  const ZH_DICT = [
    ["宫崎骏动漫风格", "Studio Ghibli anime style, hand-painted cel shading"],
    ["宫崎骏动漫", "Studio Ghibli anime illustration, vibrant cel shading"],
    ["中国水墨山水画", "traditional Chinese ink wash mountain landscape painting, brushwork, xuan paper"],
    ["水墨山水画", "traditional Chinese ink wash mountain landscape painting, brushwork"],
    ["赛博朋克雨夜", "cyberpunk rainy night neon street, wet reflective pavement"],
    ["赛博朋克", "cyberpunk sci-fi synthwave neon aesthetic"],
    ["雪山下的蓝色湖泊", "majestic snow-capped mountain peaks reflected in crystal turquoise alpine lake"],
    ["日落晚霞", "dramatic golden sunset sky with glowing clouds"],
    ["高清写实摄影", "sharp photorealistic 8k photography, ultra detailed, crisp focus"],
    ["高清摄影", "sharp 8k photography, crisp focus, detailed lighting"],
    ["写实摄影", "photorealistic 8k photography, natural lighting"],
    ["中世纪古堡", "medieval fairy-tale stone castle"],
    ["蒸汽火车", "vintage steam locomotive train"],
    ["白色猫头鹰", "majestic snowy white owl"],
    ["猫头鹰", "majestic owl"],
    ["红色跑车", "sleek crimson red sports car"],
    ["海边公路", "scenic coastal ocean highway"],
    ["樱花树下", "under blooming pink cherry blossom sakura trees"],
    ["樱花树", "blooming pink cherry blossom sakura trees"],
    ["樱花", "blooming pink cherry blossoms"],
    ["穿红围巾的少女", "young woman portrait wearing a crimson red scarf, crisp eyes"],
    ["穿红衣的少女", "young woman portrait wearing red coat, crisp eyes"],
    ["少女", "young woman portrait, crisp expressive eyes"],
    ["女孩", "young girl portrait"],
    ["男孩", "young boy"],
    ["人像", "cinematic portrait, crisp eyes, shallow depth of field"],
    ["特写", "sharp close-up portrait, bokeh"],
    ["一只橘猫", "a cute orange tabby cat"],
    ["橘猫", "cute orange tabby cat"],
    ["黑猫", "sleek black cat with bright golden eyes"],
    ["小猫", "cute fluffy kitten"],
    ["猫咪", "cute cat"],
    ["猫", "cat"],
    ["金毛犬", "fluffy golden retriever dog"],
    ["金毛", "fluffy golden retriever dog"],
    ["小狗", "cute fluffy puppy"],
    ["狗", "dog"],
    ["老虎", "majestic Bengal tiger"],
    ["猛虎", "majestic Bengal tiger"],
    ["白狼", "majestic white wolf"],
    ["狐狸", "cute red fox"],
    ["骏马", "majestic running horse"],
    ["白马", "majestic white horse"],
    ["巨龙", "epic fantasy dragon"],
    ["宇航员", "astronaut in detailed spacesuit floating in space"],
    ["太空人", "astronaut in deep space"],
    ["机器人", "futuristic detailed sci-fi robot"],
    ["机甲", "detailed giant sci-fi mecha"],
    ["武士", "armored samurai warrior"],
    ["剑客", "ancient swordsman warrior"],
    ["跑车", "sleek sports car"],
    ["汽车", "car"],
    ["孤舟", "lone wooden sailboat on calm water"],
    ["帆船", "wooden sailboat"],
    ["小船", "wooden boat"],
    ["飞机", "modern jet airplane"],
    ["火车", "vintage train"],
    ["雪山", "majestic snow-capped mountain peaks"],
    ["高山", "dramatic mountain peaks"],
    ["山水", "misty mountain landscape"],
    ["蓝色湖泊", "crystal clear turquoise alpine lake"],
    ["湖泊", "calm turquoise lake"],
    ["湖面", "mirror-like lake water"],
    ["大海", "deep blue ocean waves"],
    ["海洋", "deep blue ocean"],
    ["海浪", "dramatic ocean waves"],
    ["星空", "starry night sky with glowing stars"],
    ["满月", "glowing full moon"],
    ["月亮", "glowing moon"],
    ["极光", "vibrant green and purple aurora borealis"],
    ["北极光", "vibrant green and purple aurora borealis"],
    ["雨夜", "rainy night with wet reflections"],
    ["霓虹城市", "futuristic neon city skyline"],
    ["霓虹", "glowing neon lights"],
    ["城市", "city skyline"],
    ["街道", "atmospheric street"],
    ["窗台", "wooden windowsill"],
    ["坐在窗台", "sitting on a wooden windowsill"],
    ["看满月", "looking at the glowing full moon"],
    ["木屋", "cozy wooden cabin"],
    ["古堡", "medieval stone castle"],
    ["城堡", "medieval fairy-tale castle"],
    ["古寺", "ancient traditional Chinese temple"],
    ["寺庙", "ancient temple"],
    ["灯塔", "coastal lighthouse on rocky cliffs"],
    ["瀑布", "cascading mountain waterfall"],
    ["森林", "lush misty pine forest"],
    ["竹林", "emerald green bamboo forest"],
    ["花海", "colorful blooming flower meadow"],
    ["花园", "blooming garden"],
    ["红叶", "vibrant autumn red maple leaves"],
    ["枫叶", "autumn red maple leaves"],
    ["大雪", "heavy falling snow in winter"],
    ["雪夜", "snowy winter night"],
    ["雪中", "in falling winter snow"],
    ["雪景", "snowy winter landscape"],
    ["云雾", "ethereal morning mist and sea of clouds"],
    ["云海", "dramatic sea of clouds"],
    ["倒影", "mirror-like water reflection"],
    ["紫色倒影", "vibrant purple neon wet reflections"],
    ["晴天白云", "bright sunny blue sky with fluffy white clouds"],
    ["晴天", "bright sunny blue sky"],
    ["白云", "fluffy white clouds"],
    ["红日", "glowing crimson red rising sun"],
    ["日出", "golden sunrise"],
    ["日落", "dramatic golden sunset"],
    ["晚霞", "glowing sunset clouds"],
    ["烟花", "colorful glowing fireworks in night sky"],
    ["宇宙", "deep cosmic nebula and stars"],
    ["银河", "luminous Milky Way galaxy"],
    ["电影感", "cinematic movie still, dramatic volumetric lighting"],
    ["水墨", "traditional Chinese ink wash painting, brushwork"],
    ["国画", "traditional Chinese ink painting"],
    ["国风", "traditional Chinese aesthetic"],
    ["动漫", "anime illustration, vibrant lighting"],
    ["二次元", "anime art style, crisp lineart"],
    ["油画", "expressive fine art oil painting on canvas"],
    ["水彩", "delicate luminous watercolor painting"],
    ["素描", "detailed pencil sketch"],
    ["3D渲染", "hyperrealistic 3D Octane render, studio lighting"],
    ["写实", "photorealistic 8k, crisp detail"],
    ["高清", "8k ultra sharp, high detail"],
    ["微笑", "gentle warm smile"],
    ["粉色", "soft pastel pink tones"],
    ["紫色", "glowing purple violet tones"],
    ["红色", "vibrant crimson red"],
    ["蓝色", "deep sapphire blue"],
    ["金色", "warm golden glow"],
    ["绿色", "lush emerald green"],
    ["白色", "pure bright white"],
    ["春天", "vibrant spring"],
    ["秋天", "golden autumn"],
    ["冬天", "winter"],
    ["夜晚", "atmospheric night"],
    ["看", "looking at"],
    ["在", "in"],
    ["的", ""],
  ];

  function translatePromptToEnglish(raw) {
    const src = (raw || "").trim();
    if (!src) return { en: "majestic snow-capped mountain peaks reflected in a turquoise alpine lake at golden sunset, 8k photography", translated: false };
    // Check if contains CJK characters
    if (!/[\u4e00-\u9fff]/.test(src)) {
      return { en: src, translated: false };
    }
    let work = src;
    const hits = [];
    for (const [zh, en] of ZH_DICT) {
      if (work.includes(zh)) {
        if (en) hits.push(en);
        work = work.split(zh).join(" ");
      }
    }
    // Preserve any English words user mixed into Chinese prompt
    const engExtra = (work.match(/[A-Za-z0-9][A-Za-z0-9\-\s]*/g) || []).map((s) => s.trim()).filter(Boolean);
    const parts = [...hits, ...engExtra];
    if (parts.length === 0) {
      return { en: "cinematic ultra detailed 8k masterpiece, dramatic lighting", translated: true };
    }
    let out = parts.join(", ");
    if (!/8k|photo|anime|painting|cinematic|render|sketch/i.test(out)) {
      out += ", sharp 8k high detail, dramatic lighting";
    }
    return { en: out, translated: true };
  }

  root.AdelClipBPE = { ClipTokenizer, translatePromptToEnglish };
})(typeof self !== "undefined" ? self : globalThis);
