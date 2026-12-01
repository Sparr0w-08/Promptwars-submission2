import 'dotenv/config';
import express from 'express';
import type { Request, Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import { GoogleGenAI, Type } from '@google/genai';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT || 3000);
const GEMINI_MODEL = 'gemini-3.8-flash';

function getGeminiClient(): GoogleGenAI {
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey || apiKey === 'MY_GEMINI_API_KEY') {
    throw new Error(
      'GEMINI_API_KEY is not configured. Please add your key in Settings > Secrets.'
    );
  }
  return new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        'User-Agent': 'aistudio-build',
      },
    },
  });
}

function formatGeminiError(err: unknown): { status: number; message: string } {
  const raw = err instanceof Error ? err.message : String(err);
  if (raw.includes('GEMINI_API_KEY is not configured')) {
    return { status: 503, message: raw };
  }
  if (raw.includes('API_KEY_INVALID') || raw.includes('400')) {
    return {
      status: 400,
      message: 'Gemini API request failed (invalid key or malformed payload). Check Settings > Secrets.',
    };
  }
  if (raw.includes('PERMISSION_DENIED') || raw.includes('403')) {
    return {
      status: 403,
      message: 'Gemini API permission denied. Please verify GEMINI_API_KEY in Settings > Secrets.',
    };
  }
  if (raw.includes('RESOURCE_EXHAUSTED') || raw.includes('429')) {
    return {
      status: 429,
      message: 'Gemini API rate limit or quota exceeded. Please retry shortly.',
    };
  }
  return {
    status: 500,
    message: raw || 'Failed to reach Gemini API.',
  };
}

async function startServer() {
  const app = express();
  app.disable('x-powered-by');
  app.use((_req, res, next) => {
    res.setHeader('X-Content-Type-Options', 'nosniff');
    res.setHeader('X-Frame-Options', 'SAMEORIGIN');
    res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
    next();
  });
  app.use(express.json({ limit: '6mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({
      ok: true,
      geminiConfigured: Boolean(
        process.env.GEMINI_API_KEY && process.env.GEMINI_API_KEY !== 'MY_GEMINI_API_KEY'
      ),
    });
  });

  // Strict data directory static handler so missing /data/* returns 404 (not SPA HTML)
  const candidateDataDirs = [
    path.resolve(__dirname, 'public', 'data'),
    path.resolve(__dirname, 'data'),
  ];

  app.get('/data/:filename', (req: Request, res: Response) => {
    const rawName = String(req.params.filename || '');
    if (!rawName || rawName.includes('..') || rawName.includes('/') || rawName.includes('\\')) {
      res.status(400).json({ error: 'Invalid filename' });
      return;
    }

    for (const baseDir of candidateDataDirs) {
      const resolved = path.resolve(baseDir, rawName);
      if (!resolved.startsWith(baseDir + path.sep)) {
        continue;
      }
      if (fs.existsSync(resolved) && fs.statSync(resolved).isFile()) {
        res.sendFile(resolved);
        return;
      }
    }

    res.status(404).json({ error: `Data file not found: ${rawName}` });
  });

  // Grounded Commander Q&A endpoint using gemini-2.5-flash
  app.post('/api/gemini/ask', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        question?: unknown;
        context?: unknown;
        history?: unknown;
      };

      if (typeof body?.question !== 'string' || !body.question.trim()) {
        res.status(400).json({ error: 'Question must be a non-empty string.' });
        return;
      }

      const question = body.question.trim().slice(0, 1000);
      const contextJson = JSON.stringify(body.context ?? {}).slice(0, 120000);
      const historyItems = Array.isArray(body.history)
        ? body.history
            .slice(-6)
            .filter(
              (item): item is { role: string; text: string } =>
                Boolean(item) &&
                typeof (item as { role?: unknown }).role === 'string' &&
                typeof (item as { text?: unknown }).text === 'string'
            )
            .map((item) => `${item.role.toUpperCase()}: ${item.text.slice(0, 600)}`)
            .join('\n')
        : '';

      const ai = getGeminiClient();

      const systemInstruction = [
        'You are the AI Operations Analyst for the ISRO Disaster Management Support Programme (DMSP) Chennai Flood Response Command Dashboard.',
        'Answer ONLY using facts, zone IDs, counts, and numbers explicitly present in the attached JSON context. If a detail is not in the JSON, reply "Not present in mission data." Never estimate or invent numbers.',
        'Always cite exact Zone IDs (e.g., zone_id / h3_index), ranks, access modes (`road` or `boat_or_air`), and assigned resource counts from MISSION_DATA_CONTEXT when answering.',
        'Keep responses concise, structured, and directly actionable for an emergency commander (under 160 words unless detailed breakdown is requested).',
      ].join(' ');

      const prompt = [
        'MISSION_DATA_CONTEXT:',
        contextJson,
        historyItems ? `\nRECENT_CONVERSATION:\n${historyItems}` : '',
        `\nCOMMANDER_QUESTION: ${question}`,
      ]
        .filter(Boolean)
        .join('\n');

      const response = await ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: prompt,
        config: {
          systemInstruction,
        },
      });

      const answer = response.text?.trim();
      if (!answer) {
        res.status(502).json({ error: 'Gemini returned an empty response.' });
        return;
      }

      res.json({
        answer,
        model: GEMINI_MODEL,
      });
    } catch (err) {
      const formatted = formatGeminiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  // Grounded Zone Justification generator (2-3 sentences) using gemini-2.5-flash
  app.post('/api/gemini/explain-zone', async (req: Request, res: Response) => {
    try {
      const body = req.body as {
        zone?: unknown;
        detectionsInZone?: unknown;
        missionMeta?: unknown;
      };

      if (!body?.zone || typeof body.zone !== 'object') {
        res.status(400).json({ error: 'Valid zone payload is required.' });
        return;
      }

      const ai = getGeminiClient();

      const payloadString = JSON.stringify({
        zone: body.zone,
        detectionsInZone: body.detectionsInZone ?? [],
        missionMeta: body.missionMeta ?? {},
      }).slice(0, 32000);

      const response = await ai.models.generateContent({
        model: GEMINI_MODEL,
        contents: `Generate a grounded 2-3 sentence tactical dispatch justification strictly from this zone payload:\n${payloadString}`,
        config: {
          systemInstruction:
            'You are an ISRO DMSP emergency dispatch analyst. Write a crisp 2-3 sentence operational justification strictly citing ONLY the numbers, access_mode, detections, flood metrics, and assigned_resources present in the provided JSON. Never invent numbers.',
          responseMimeType: 'application/json',
          responseSchema: {
            type: Type.OBJECT,
            properties: {
              justification: {
                type: Type.STRING,
                description:
                  'A grounded 2-3 sentence dispatch justification citing exact figures from the zone JSON.',
              },
            },
            required: ['justification'],
          },
        },
      });

      const rawText = (response.text ?? '{}').trim();
      const parsed = JSON.parse(rawText) as { justification?: string };
      if (!parsed.justification) {
        res.status(502).json({ error: 'Gemini did not return a justification string.' });
        return;
      }

      res.json({
        justification: parsed.justification.trim(),
        model: GEMINI_MODEL,
      });
    } catch (err) {
      const formatted = formatGeminiError(err);
      res.status(formatted.status).json({ error: formatted.message });
    }
  });

  // Vite dev middleware or static dist serving
  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(__dirname, 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`ISRO DMSP Command Server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
