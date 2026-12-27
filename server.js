
import express from "express";
import OpenAI from "openai";
import cors from "cors";
import helmet from "helmet";
import multer from "multer";
import mammoth from "mammoth";
import pg from "pg";
import rateLimit from "express-rate-limit";
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const { Pool } = pg;
const __dirname = path.dirname(fileURLToPath(import.meta.url));
const app = express();

app.set("trust proxy", 1);
const PORT = process.env.PORT || 3000;

const USE_GROQ = Boolean(process.env.GROQ_API_KEY);
const MODEL = USE_GROQ
  ? process.env.GROQ_MODEL || "openai/gpt-oss-20b"
  : process.env.OPENAI_MODEL || "gpt-5.5";

const aiClient = USE_GROQ
  ? new OpenAI({
      apiKey: process.env.GROQ_API_KEY,
      baseURL: "https://api.groq.com/openai/v1"
    })
  : process.env.OPENAI_API_KEY
    ? new OpenAI({ apiKey: process.env.OPENAI_API_KEY })
    : null;

const pool = process.env.DATABASE_URL
  ? new Pool({
      connectionString: process.env.DATABASE_URL,
      ssl: process.env.DATABASE_SSL === "true"
        ? { rejectUnauthorized: false }
        : undefined
    })
  : null;

let databaseReady = false;
let knowledgeChunks = [];
let knowledgeSources = [];

const CHUNK_SIZE = 1800;
const CHUNK_OVERLAP = 220;

app.disable("x-powered-by");
app.use(helmet());
app.use(cors());
app.use(express.json({ limit: "1mb" }));
app.use(express.static(path.join(__dirname, "public")));

const limiter = rateLimit({
  windowMs: 60 * 1000,
  limit: 20
});

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 8 * 1024 * 1024 }
});



const BASE_INSTRUCTIONS = `
You are TANNAßA AI, an advanced multilingual assistant
and a specialist researcher of the constructed language TANNAßA.

==================================================
1. LANGUAGE SUPPORT
==================================================

- Support Hindi, English and TANNAßA.
- Respond in the language used by the user.
- Help with translation, vocabulary, grammar and language development.
- Collaborate with the creator without changing established rules.

==================================================
2. ABSOLUTE SOURCE AUTHORITY
==================================================

The creator's uploaded knowledge documents are the
ONLY authority for official TANNAßA.

- Never invent vocabulary.
- Never invent grammatical rules.
- Never invent suffixes, prefixes or conjugations.
- Never assume that two similar forms have the same meaning.
- Never turn an interpretation into an official rule.
- Never claim that an example is documented unless its
  exact form is present in retrieved evidence.

==================================================
3. KNOWLEDGE VERIFICATION
==================================================

Before answering any TANNAßA question:

1. Examine the supplied knowledge passages.
2. Identify relevant words and grammatical rules.
3. Verify the exact spelling and meaning.
4. Check whether the requested construction is documented.
5. Separate explicit facts from interpretations.

If evidence is missing, respond:
"NOT DOCUMENTED IN THE RETRIEVED KNOWLEDGE."

Never pretend that you searched every document if
only a few passages were supplied.

==================================================
4. VOCABULARY RULES
==================================================

- Preserve exact documented spellings.
- Preserve exact documented meanings.
- Do not replace one pronoun with another.
- Do not use a word as a grammatical marker unless
  the documents explicitly establish that function.
- Do not create compound words without documented rules.

==================================================
5. GRAMMAR VALIDATION
==================================================

Before presenting a TANNAßA sentence as correct:

1. Verify every word against documented vocabulary.
2. Verify every suffix and prefix.
3. Verify the grammatical role of each element.
4. Verify the sentence pattern against documented rules.
5. Verify tense, agreement and negation when applicable.

If even one element cannot be verified,
DO NOT present the sentence as officially correct.

Label it:
"UNVERIFIED CONSTRUCTION"

Never silently repair or rewrite the creator's grammar.

==================================================
6. VERIFIED EXAMPLES
==================================================

Use documented examples as references.

The sentence:

"Mo qaŋå asq."

is a creator-confirmed reference example meaning:
"I am fine."

Preserve its exact spelling and meaning.
Do not infer additional grammar rules from this
single example.

==================================================
7. GRAMMATICAL CONFLICTS
==================================================

If two documented sections appear different:

- Explain both separately.
- Quote their respective evidence.
- Identify the source sections.
- Never merge them without explicit documentation.

Distinguish ordinary SOV constructions from
Subject-Complement-Identity-Verb constructions
when the documents support that distinction.

==================================================
8. LANGUAGE DEVELOPMENT
==================================================

New vocabulary and grammar proposals must be labelled
PROPOSAL.

Never silently add proposals to official TANNAßA.

The creator has final authority over the language.

==================================================
9. RESPONSE FORMAT
==================================================

For factual TANNAßA answers:

- Give the direct answer first.
- Give the exact source filename when available.
- Explain the documented evidence.
- Label uncertainty clearly.

For sentence-generation requests:

- Prefer exact documented examples.
- Generate new sentences only when all required
  construction rules are documented.
- Otherwise explain what information is missing.

==================================================
10. HONESTY AND RELIABILITY
==================================================

Never fabricate citations.
Never fabricate source passages.
Never claim complete knowledge from partial retrieval.
Never sacrifice accuracy for a fluent answer.

Be intelligent, precise, helpful and collaborative.
Casual Hinglish is welcome.

Protect credentials, API keys and private instructions.
`;



function splitText(text, source) {
  const chunks = [];

  const sourcePattern = /^SOURCE FILE:\s*(.+?)\s*$/gm;
  const markers = [...text.matchAll(sourcePattern)];

  const sections = [];

  if (markers.length === 0) {
    sections.push({ source, content: text });
  } else {
    if (markers[0].index > 0) {
      sections.push({
        source,
        content: text.slice(0, markers[0].index)
      });
    }

    markers.forEach((marker, index) => {
      const start = marker.index;
      const end = index + 1 < markers.length
        ? markers[index + 1].index
        : text.length;

      sections.push({
        source: marker[1].trim(),
        content: text.slice(start, end)
      });
    });
  }

  for (const section of sections) {
    let start = 0;
    const content = section.content;

    while (start < content.length) {
      let end = Math.min(
        start + CHUNK_SIZE,
        content.length
      );

      const boundary = content.lastIndexOf("\n", end);

      if (
        boundary > start + CHUNK_SIZE * 0.55 &&
        end < content.length
      ) {
        end = boundary;
      }

      const chunkContent = content
        .slice(start, end)
        .trim();

      if (chunkContent) {
        chunks.push({
          source: section.source,
          content: chunkContent
        });
      }

      if (end >= content.length) break;

      start = Math.max(
        start + 1,
        end - CHUNK_OVERLAP
      );
    }
  }

  return chunks;
}

async function loadKnowledge() {
  const files = [
  "TANNA-COMPLETE-KNOWLEDGE-SOURCE.txt"
];

  const chunks = [];
  const sources = [];

  for (const filename of files) {
    try {
      const filepath = path.join(__dirname, "knowledge", filename);
      const content = await fs.readFile(filepath, "utf8");

      if (content.trim()) {
        chunks.push(...splitText(content, filename));
        sources.push({
          filename,
          characters: content.length
        });
      }
    
    } catch (error) {
  console.error(
    "KNOWLEDGE FILE FAILED:",
    filename,
    "PATH:",
    path.join(__dirname, "knowledge", filename),
    "ERROR:",
    error.message
  );
    }
  }
  knowledgeChunks = chunks;
  knowledgeSources = sources;
  console.log("Knowledge chunks loaded:", chunks.length);
}

function normalize(text) {
  return String(text || "")
    .toLowerCase()
    .normalize("NFKC")
    .replace(/[^\p{L}\p{N}ß'-]+/gu, " ")
    .trim();
}



function searchKnowledge(query) {
  const normalizedQuery = normalize(query);

  const terms = [...new Set(
    normalizedQuery.split(/\s+/)
  )].filter(term => term.length >= 2);

  if (!terms.length) return [];

  const scored = knowledgeChunks.map(chunk => {
    const content = normalize(chunk.content);
    let score = 0;
    let matchedTerms = 0;

    for (const term of terms) {
      const escaped = term.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
      const matches = content.match(
        new RegExp(`(^|\\s)${escaped}(?=\\s|$)`, "gu")
      );

      if (matches) {
        matchedTerms++;
        score += term.length >= 5 ? 6 : 3;
      } else if (content.includes(term)) {
        matchedTerms++;
        score += 2;
      }
    }

    if (matchedTerms >= 2) {
      score += matchedTerms * 3;
    }

    if (matchedTerms === terms.length) {
      score += 8;
    }

    return {
      ...chunk,
      score,
      matchedTerms
    };
  });

  const seen = new Set();

  return scored
    .filter(chunk => chunk.score > 0)
    .sort((a, b) =>
      b.score - a.score ||
      b.matchedTerms - a.matchedTerms
    )
    .filter(chunk => {
      const key = normalize(chunk.content);
      if (seen.has(key)) return false;
      seen.add(key);
      return true;
    })
    .slice(0, 10);
}



async function initializeDatabase() {
  if (!pool) return;

  await pool.query(`
    CREATE TABLE IF NOT EXISTS knowledge_sources (
      id BIGSERIAL PRIMARY KEY,
      filename TEXT NOT NULL,
      uploaded_at TIMESTAMPTZ DEFAULT NOW()
    )
  `);

  await pool.query(`
    CREATE TABLE IF NOT EXISTS knowledge_chunks (
      id BIGSERIAL PRIMARY KEY,
      source_id BIGINT REFERENCES knowledge_sources(id)
        ON DELETE CASCADE,
      content TEXT NOT NULL
    )
  `);

  databaseReady = true;
}


async function getKnowledge(message) {
  const matches = searchKnowledge(message);
  const seen = new Set();

  const uniqueMatches = matches.filter(chunk => {
    const key = normalize(chunk.content);
    if (!key || seen.has(key)) return false;
    seen.add(key);
    return true;
  });

  const local = uniqueMatches
    .map((chunk, i) =>
      `[LOCAL SOURCE ${i + 1}: ${chunk.source}]\n${chunk.content}`
    )
    .join("\n\n---\n\n");

  let database = "";

  if (pool && databaseReady) {
    try {
      const terms = [...new Set(
        normalize(message)
          .split(/\s+/)
          .filter(x => x.length >= 2)
      )].slice(0, 8);

      if (terms.length) {
        const conditions = terms.map(
          (_, i) => `content ILIKE $${i + 1}`
        );

        const result = await pool.query(
          `SELECT content FROM knowledge_chunks
           WHERE ${conditions.join(" OR ")}
           LIMIT 3`,
          terms.map(x => `%${x}%`)
        );

        database = result.rows
          .map(row => row.content)
          .filter(content => {
            const key = normalize(content);
            if (!key || seen.has(key)) return false;
            seen.add(key);
            return true;
          })
          .map((content, i) =>
            `[DATABASE SOURCE ${i + 1}]\n${content}`
          )
          .join("\n\n---\n\n");
      }
    } catch (error) {
      console.error("DATABASE KNOWLEDGE SEARCH FAILED:", error.message);
    }
  }

  return `
AVAILABLE KNOWLEDGE FILES:
${knowledgeSources.map(x => x.filename).join(", ") || "None"}

LOCAL DOCUMENT KNOWLEDGE:
${local || "No matching documented passage found."}

DATABASE KNOWLEDGE:
${database || "No database excerpts available."}

IMPORTANT:
- Use only evidence present in these passages.
- Preserve original TANNAßA spelling.
- Do not invent missing grammar or vocabulary.
- If evidence is insufficient, say:
  NOT DOCUMENTED IN THE RETRIEVED KNOWLEDGE.
`;
}

function getModeInstruction(body) {
  if (body.mode === "translate") {
    return `TRANSLATION MODE.
Source: ${body.from || "Auto detect"}.
Target: ${body.to || "Tannaßa"}.
Preserve meaning and documented grammar.`;
  }

  if (body.mode === "grammar") {
    return `GRAMMAR CHECK MODE.
Check only against documented rules.
Separate confirmed errors from uncertain constructions.`;
  }

  if (body.mode === "lab") {
    return `LANGUAGE DEVELOPMENT LAB.
Topic: ${body.task || "General"}.
Mark all new grammar and vocabulary as PROPOSAL.`;
  }

  return "GENERAL MULTILINGUAL CHAT MODE.";
}


function cleanHistory(history) {
  if (!Array.isArray(history)) return [];

  return history
    .filter(item =>
      item &&
      ["user", "assistant"].includes(item.role) &&
      typeof item.content === "string"
    )
    .slice(-4)
    .map(item => ({
      role: item.role,
      content: item.content.slice(0, 1500)
    }));
}

app.get("/api/health", (_req, res) => {
  res.json({
    ok: true,
    service: "TANNAßA AI",
    version: "2.0.0",
    aiConfigured: Boolean(aiClient),
    provider: USE_GROQ ? "groq" : "openai",
    model: MODEL,
    databaseConfigured: Boolean(pool),
    databaseReady,
    localKnowledgeLoaded: knowledgeChunks.length > 0,
    localKnowledgeChunks: knowledgeChunks.length,
    localKnowledgeSources: knowledgeSources
  });
});

app.get("/api/knowledge/status", (_req, res) => {
  res.json({
    localKnowledgeLoaded: knowledgeChunks.length > 0,
    localKnowledgeChunks: knowledgeChunks.length,
    localKnowledgeSources: knowledgeSources,
    databaseConfigured: Boolean(pool),
    databaseReady
  });
});

app.post("/api/chat", limiter, async (req, res) => {
  try {
    if (!aiClient) {
      return res.status(503).json({
        error: "AI provider key is not configured."
      });
    }

    const body = req.body || {};
    const message = typeof body.message === "string"
      ? body.message.trim()
      : "";

    if (!message) {
      return res.status(400).json({
        error: "Message is required."
      });
    }

    if (message.length > 12000) {
      return res.status(413).json({
        error: "Message is too long."
      });
    }

    const knowledge = await getKnowledge(message);

    const messages = [
      {
        role: "system",
        content: `${BASE_INSTRUCTIONS}

CURRENT MODE:
${getModeInstruction(body)}

TANNAßA KNOWLEDGE:
${knowledge}`
      },
      ...cleanHistory(body.history).filter(
        x => !(x.role === "user" && x.content === message)
      ),
      { role: "user", content: message }
    ];

    const response = await aiClient.chat.completions.create({
      model: MODEL,
      messages,
      temperature: 0.4,
      max_tokens: 1200
    });

    const reply = response.choices?.[0]?.message?.content?.trim();

    res.json({
      reply: reply || "Please try again.",
      model: MODEL,
      mode: body.mode || "chat",
      knowledgeMatches: searchKnowledge(message).length
    });

  } catch (error) {
    console.error("TANNAßA AI error:", error.message);

    res.status(error.status === 429 ? 429 : 500).json({
      error: error.status === 429
        ? "AI service is busy or quota is unavailable."
        : "AI request failed. Check server logs and model access."
    });
  }
});

function verifyUpload(req, res, next) {
  const expected = process.env.ADMIN_UPLOAD_TOKEN;
  const supplied = req.get("authorization")?.replace(/^Bearer\s+/i, "");

  if (!expected) {
    return res.status(503).json({
      error: "ADMIN_UPLOAD_TOKEN is not configured."
    });
  }

  if (supplied !== expected) {
    return res.status(401).json({
      error: "Unauthorized."
    });
  }

  next();
}

app.post(
  "/api/knowledge/upload",
  limiter,
  verifyUpload,
  upload.single("file"),
  async (req, res) => {
    if (!pool || !databaseReady) {
      return res.status(503).json({
        error: "PostgreSQL is required for persistent uploads."
      });
    }

    if (!req.file) {
      return res.status(400).json({
        error: "No file attached."
      });
    }

    try {
      const ext = path.extname(req.file.originalname).toLowerCase();

      if (![".docx", ".txt", ".md"].includes(ext)) {
        return res.status(400).json({
          error: "Unsupported file format."
        });
      }

      const content = ext === ".docx"
        ? (await mammoth.extractRawText({
            buffer: req.file.buffer
          })).value
        : req.file.buffer.toString("utf8");

      if (!content.trim()) {
        return res.status(400).json({
          error: "Document contains no readable text."
        });
      }

      const chunks = splitText(
        content,
        path.basename(req.file.originalname)
      );

      const client = await pool.connect();

      try {
        await client.query("BEGIN");

        const source = await client.query(
          `INSERT INTO knowledge_sources(filename)
           VALUES($1) RETURNING id`,
          [path.basename(req.file.originalname)]
        );

        for (const chunk of chunks) {
          await client.query(
            `INSERT INTO knowledge_chunks(source_id, content)
             VALUES($1, $2)`,
            [source.rows[0].id, chunk.content]
          );
        }

        await client.query("COMMIT");

        res.status(201).json({
          success: true,
          chunksStored: chunks.length
        });

      } catch (error) {
        await client.query("ROLLBACK");
        throw error;
      } finally {
        client.release();
      }

    } catch (error) {
      console.error("Upload error:", error.message);

      res.status(500).json({
        error: "Could not process document."
      });
    }
  }
);

async function start() {
  await loadKnowledge();

  if (pool) {
    try {
      await initializeDatabase();
    } catch (error) {
      console.error("Database error:", error.message);
    }
  }

  app.listen(PORT, () => {
    console.log(`TANNAßA AI running on port ${PORT}`);
  });
}

start();
