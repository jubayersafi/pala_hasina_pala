import 'dotenv/config';
import express from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, ThinkingLevel } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = 3000;
const REFERENCE_AUDIO_PATH = path.resolve(
  __dirname,
  'public/assets/aistudio/tanjina_akther_541f82d6.mp3'
);

function getAiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    throw new Error('GEMINI_API_KEY is not configured in environment secrets.');
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      apiVersion: 'v1beta',
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

const VOICE_CACHE_DIR = path.resolve(__dirname, 'public/assets/voices');
fs.mkdirSync(VOICE_CACHE_DIR, { recursive: true });

// In-memory cache for analyzed reference vocal profile and generated WAV clips
let cachedToneProfile: string | null = null;
const voiceCache = new Map<string, Buffer>();
const voicePending = new Map<string, Promise<Buffer>>();

const VERIFIED_REFERENCE_TONE =
  'Older Bangladeshi female in her late 60s, Dhaka Bengali accent. Lower chest-resonant pitch, slightly raspy, weathered, gravelly vocal texture. Deliberate, commanding, authoritative cadence with emphatic pauses and defiant political delivery.';

async function analyzeReferenceVoiceTone(ai: GoogleGenAI): Promise<string> {
  if (cachedToneProfile) return cachedToneProfile;

  if (!fs.existsSync(REFERENCE_AUDIO_PATH)) {
    cachedToneProfile = VERIFIED_REFERENCE_TONE;
    return cachedToneProfile;
  }

  try {
    const mp3Base64 = fs.readFileSync(REFERENCE_AUDIO_PATH).toString('base64');
    const response = await ai.models.generateContent({
      model: 'gemini-4-hydrogen',
      contents: {
        parts: [
          {
            inlineData: {
              mimeType: 'audio/mp3',
              data: mp3Base64,
            },
          },
          {
            text:
              'Analyze the speaker vocal characteristics in this Bengali audio clip (age, gender, pitch register, nasal/raspy texture, Dhaka Bangladeshi accent, cadence, speed, emotional energy) in one concise voice-direction style prompt (under 45 words) so a TTS model can reproduce the exact same vocal tone and delivery.',
          },
        ],
      },
      config: {
        thinkingConfig: { thinkingLevel: ThinkingLevel.LOW },
      },
    });

    const extracted = (response.text || '').trim();
    cachedToneProfile = extracted.length > 10 ? extracted : VERIFIED_REFERENCE_TONE;
    return cachedToneProfile;
  } catch (err) {
    console.warn('Reference tone analysis fallback used:', err instanceof Error ? err.message : err);
    cachedToneProfile = VERIFIED_REFERENCE_TONE;
    return cachedToneProfile;
  }
}

type VoiceClipId =
  | 'boss-cry'
  | 'boss-taunt'
  | 'boss-defeat'
  | 'hero-chase'
  | 'minion-slogan'
  | 'minion-cry'
  | 'bye-hasina';

function getDiskClipPath(clipId: VoiceClipId): string {
  if (clipId === 'minion-cry') return path.join(VOICE_CACHE_DIR, `${clipId}.v3.wav`);
  if (clipId === 'boss-cry' || clipId === 'boss-taunt') return path.join(VOICE_CACHE_DIR, `${clipId}.v4.wav`);
  return path.join(VOICE_CACHE_DIR, `${clipId}.wav`);
}

function isQuotaError(err: unknown): boolean {
  const msg = err instanceof Error ? err.message : String(err);
  return msg.includes('429') || msg.includes('RESOURCE_EXHAUSTED') || msg.includes('Quota exceeded');
}

async function synthesizeWithModel(
  ai: GoogleGenAI,
  model: 'gemini-3.8-flash-tts' | 'gemini-3.8-flash-lite-tts',
  text: string,
  style: string,
  voiceName: string,
  clipId: VoiceClipId
): Promise<Buffer> {
  const response = await ai.models.generateContent({
    model,
    contents: [
      {
        role: 'user',
        parts: [
          {
            text,
            speechMetadata: {
              style,
            },
          },
        ],
      },
    ],
    config: {
      responseModalities: ['AUDIO'],
      speechConfig: {
        voiceConfig: {
          prebuiltVoiceConfig: { voiceName },
        },
      },
    },
  });

  const base64Audio = response.candidates?.[0]?.content?.parts?.[0]?.inlineData?.data;
  if (!base64Audio) {
    throw new Error(`TTS model (${model}) returned no audio data for clip "${clipId}".`);
  }

  const wavBuffer = Buffer.from(base64Audio, 'base64');
  if (wavBuffer.length < 44 || wavBuffer.subarray(0, 4).toString('ascii') !== 'RIFF') {
    throw new Error(`TTS model (${model}) returned invalid WAV data for clip "${clipId}".`);
  }
  return wavBuffer;
}

async function generateVoiceClip(clipId: VoiceClipId): Promise<Buffer> {
  const existing = voiceCache.get(clipId);
  if (existing) return existing;

  const diskPath = getDiskClipPath(clipId);
  if (fs.existsSync(diskPath)) {
    const diskBuf = fs.readFileSync(diskPath);
    if (diskBuf.length > 44 && diskBuf.subarray(0, 4).toString('ascii') === 'RIFF') {
      voiceCache.set(clipId, diskBuf);
      return diskBuf;
    }
  }

  const inflight = voicePending.get(clipId);
  if (inflight) return inflight;

  const job = (async () => {
    const ai = getAiClient();
    const referenceTone =
      clipId === 'boss-cry' || clipId === 'boss-taunt'
        ? await analyzeReferenceVoiceTone(ai)
        : '';

    let text = '';
    let style = '';
    let voiceName = 'Kore';
    let preferredModels: Array<'gemini-3.8-flash-tts' | 'gemini-3.8-flash-lite-tts'> = [
      'gemini-3.8-flash-tts',
      'gemini-3.8-flash-lite-tts',
    ];

    if (clipId === 'boss-cry') {
      text = 'মুদি আমাকে বাঁচাও! মুদি আমাকে বাঁচাও!';
      style = `Mature older Bangladeshi female speaker matching this exact vocal tone: ${referenceTone} Deeper, older, slightly raspy female voice crying out urgently in breathless panic and desperation in Dhaka Bengali.`;
      voiceName = 'Kore';
    } else if (clipId === 'boss-taunt') {
      text = 'এটা আমার বাপের দেশ!';
      style = `Mature older Bangladeshi female speaker matching this exact vocal tone: ${referenceTone} Speak with heavy commanding authority, chest-deep rasp, deliberate emphasis and fierce political defiance in Dhaka Bengali.`;
      voiceName = 'Kore';
    } else if (clipId === 'minion-slogan') {
      text = 'জয় বঙ্গবল্টু!';
      style =
        'Rowdy, excited young Bangladeshi male street henchman shouting a cheeky political slogan loudly in clear Dhaka Bengali.';
      voiceName = 'Puck';
    } else if (clipId === 'minion-cry') {
      text = 'আপা! মেরে ফেললো রে!';
      style =
        'Natural, authentic human voice of a young Bangladeshi man crying out in sudden panic and pain in Dhaka Bengali, trembling tearful desperate voice as if getting hit and begging his leader Apa for help.';
      voiceName = 'Charon';
      preferredModels = ['gemini-3.8-flash-lite-tts', 'gemini-3.8-flash-tts'];
    } else if (clipId === 'bye-hasina') {
      text = 'Bye Hasina!';
      style =
        'Warm, calm older Indian male statesman waving goodbye with a gentle, confident, slightly raspy South Asian English accent.';
      voiceName = 'Charon';
      preferredModels = ['gemini-3.8-flash-lite-tts', 'gemini-3.8-flash-tts'];
    } else {
      text = 'ওই ডাইনি খাড়া!';
      style =
        'Energetic young Bangladeshi male neighborhood defender shouting an urgent warning chase command in clear Dhaka Bengali, loud and determined.';
      voiceName = 'Fenrir';
    }

    let lastErr: unknown = null;
    for (const model of preferredModels) {
      for (let attempt = 0; attempt < 2; attempt++) {
        try {
          const wavBuffer = await synthesizeWithModel(ai, model, text, style, voiceName, clipId);
          voiceCache.set(clipId, wavBuffer);
          fs.writeFileSync(diskPath, wavBuffer);
          return wavBuffer;
        } catch (err) {
          lastErr = err;
          if (isQuotaError(err)) {
            console.warn(`TTS quota limit hit on ${model} for [${clipId}], trying fallback model if available.`);
            break;
          }
          if (attempt < 1) {
            await new Promise((r) => setTimeout(r, 500));
          }
        }
      }
    }
    throw lastErr instanceof Error ? lastErr : new Error('TTS synthesis failed.');
  })();

  voicePending.set(clipId, job);
  try {
    return await job;
  } finally {
    voicePending.delete(clipId);
  }
}

async function startServer() {
  const app = express();
  app.use(express.json());

  app.get('/api/health', (_req, res) => {
    res.json({ ok: true });
  });

  app.get('/api/voice/tone-profile', async (_req, res) => {
    try {
      const ai = getAiClient();
      const profile = await analyzeReferenceVoiceTone(ai);
      res.json({ profile });
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to analyze reference audio.';
      res.status(500).json({ error: message });
    }
  });

  app.get('/api/voice/:clipId', async (req, res) => {
    const { clipId } = req.params;
    if (
      clipId !== 'boss-cry' &&
      clipId !== 'boss-taunt' &&
      clipId !== 'boss-defeat' &&
      clipId !== 'hero-chase' &&
      clipId !== 'minion-slogan' &&
      clipId !== 'minion-cry' &&
      clipId !== 'bye-hasina'
    ) {
      res.status(400).json({ error: 'Invalid voice clip id.' });
      return;
    }

    const directMp3Map: Partial<Record<VoiceClipId, string>> = {
      'boss-cry': path.resolve(__dirname, 'public/assets/aistudio/__________________APA_7c8d4d1a.mp3'),
      'boss-taunt': path.resolve(__dirname, 'public/assets/aistudio/___________________APA_20c07a60.mp3'),
      'boss-defeat': path.resolve(__dirname, 'public/assets/aistudio/_________________APA__1__3999a6f1.mp3'),
    };
    const directFile = directMp3Map[clipId];
    if (directFile && fs.existsSync(directFile)) {
      res.setHeader('Content-Type', 'audio/mpeg');
      res.setHeader('Cache-Control', 'public, max-age=3600');
      res.sendFile(directFile);
      return;
    }

    try {
      const wavBuffer = await generateVoiceClip(clipId);
      res.setHeader('Content-Type', 'audio/wav');
      res.setHeader('Cache-Control', 'public, max-age=3600');
      res.send(wavBuffer);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Failed to synthesize voice audio.';
      console.error(`Voice generation error [${clipId}]:`, message);
      res.status(500).json({ error: message });
    }
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer();
