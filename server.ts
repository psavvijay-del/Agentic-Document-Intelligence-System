import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import multer from 'multer';
import { z } from 'zod';
import { createServer as createViteServer } from 'vite';
import {
  computeDashboardStats,
  createId,
  getDb,
  getStorageStats,
  REPORTS_DIR,
  saveDb,
  UPLOADS_DIR,
} from './server/db';
import { isGeminiConfigured, resolveModel, testGeminiConnection } from './server/gemini';
import {
  orchestrateDocumentPipeline,
  retrieveRelevantChunks,
  runAnalysisAgent,
  runClassificationAgent,
  runComparisonAgent,
  runDocumentProcessingAgent,
  runExtractionAgent,
  runQuestionAnsweringAgent,
  runReportGenerationAgent,
  runSummarizationAgent,
} from './server/agents/orchestrator';
import {
  isPathConfined,
  MAX_FILE_SIZE_BYTES,
  sanitizeFilename,
  validateUploadFile,
} from './server/utils/textPipeline';

const PORT = Number(process.env.PORT) || 3000;
const app = express();

app.use(express.json({ limit: '2mb' }));

// Ensure upload/report directories exist
getDb();

const storage = multer.diskStorage({
  destination: (_req, _file, cb) => cb(null, UPLOADS_DIR),
  filename: (_req, file, cb) => {
    const safe = sanitizeFilename(file.originalname);
    cb(null, `${createId('upl')}_${safe}`);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: MAX_FILE_SIZE_BYTES, files: 10 },
  fileFilter: (_req, file, cb) => {
    const check = validateUploadFile(file.originalname, 1);
    if (!check.valid) {
      cb(new Error(check.error || 'Unsupported file type.'));
      return;
    }
    cb(null, true);
  },
});

// SYSTEM
app.get('/api/health', (_req, res) => {
  res.json({
    status: 'ok',
    geminiConfigured: isGeminiConfigured(),
    activeModel: resolveModel(getDb().settings.model),
    timestamp: new Date().toISOString(),
  });
});

app.get('/api/dashboard/stats', (_req, res) => {
  const db = getDb();
  res.json(computeDashboardStats(db));
});

// DOCUMENTS
app.post('/api/documents/upload', (req, res) => {
  upload.array('files', 10)(req, res, async (err) => {
    if (err) {
      res.status(400).json({ error: err instanceof Error ? err.message : 'File upload failed.' });
      return;
    }

    const files = (req.files as Express.Multer.File[] | undefined) ?? [];
    if (files.length === 0) {
      res.status(400).json({ error: 'No files were uploaded.' });
      return;
    }

    const autoProcess = req.body?.autoProcess !== 'false';
    const consentAcknowledged = req.body?.consentAcknowledged === 'true';

    const db = getDb();
    if (consentAcknowledged && !db.settings.externalAiConsentGiven) {
      db.settings.externalAiConsentGiven = true;
    }

    const createdDocs = [];
    for (const file of files) {
      const check = validateUploadFile(file.originalname, file.size);
      if (!check.valid) {
        if (fs.existsSync(file.path)) fs.unlinkSync(file.path);
        continue;
      }

      const safeName = sanitizeFilename(file.originalname);
      const id = createId('doc');
      const now = new Date().toISOString();
      const docRecord = {
        id,
        userId: 'user_admin',
        filename: safeName,
        originalName: safeName,
        fileType: check.extension.replace('.', '').toUpperCase(),
        fileSize: file.size,
        pageCount: 1,
        filePath: file.path,
        category: 'General Documents' as const,
        categoryConfidence: 0,
        categoryExplanation: 'Pending classification.',
        extractedText: '',
        processingStatus: 'pending' as const,
        uploadedAt: now,
        updatedAt: now,
      };
      db.documents.unshift(docRecord);
      db.processingHistory.unshift({
        id: createId('ph'),
        documentId: id,
        filename: safeName,
        operation: 'Document Upload',
        status: 'success',
        createdAt: now,
      });
      createdDocs.push(docRecord);
    }

    saveDb(db);

    if (createdDocs.length === 0) {
      res.status(400).json({ error: 'None of the uploaded files passed validation.' });
      return;
    }

    if (autoProcess) {
      // Run extraction + AI pipeline synchronously for quick files or sequentially for deterministic feedback
      for (const doc of createdDocs) {
        try {
          await orchestrateDocumentPipeline(doc.id, consentAcknowledged || db.settings.externalAiConsentGiven);
        } catch {
          // Status & errorMessage are recorded on the document itself
        }
      }
    }

    const freshDb = getDb();
    const updated = createdDocs.map((c) => freshDb.documents.find((d) => d.id === c.id) ?? c);
    res.status(201).json({ documents: updated });
  });
});

app.get('/api/documents', (req, res) => {
  const db = getDb();
  const q = typeof req.query.q === 'string' ? req.query.q.trim().toLowerCase() : '';
  const category = typeof req.query.category === 'string' ? req.query.category : '';
  const status = typeof req.query.status === 'string' ? req.query.status : '';
  const sort = typeof req.query.sort === 'string' ? req.query.sort : 'newest';

  let list = [...db.documents];
  if (q) {
    list = list.filter(
      (d) =>
        d.filename.toLowerCase().includes(q) ||
        d.category.toLowerCase().includes(q) ||
        d.extractedText.toLowerCase().includes(q),
    );
  }
  if (category && category !== 'all') {
    list = list.filter((d) => d.category === category);
  }
  if (status && status !== 'all') {
    list = list.filter((d) => d.processingStatus === status);
  }

  switch (sort) {
    case 'oldest':
      list.sort((a, b) => a.uploadedAt.localeCompare(b.uploadedAt));
      break;
    case 'name':
      list.sort((a, b) => a.filename.localeCompare(b.filename));
      break;
    case 'size':
      list.sort((a, b) => b.fileSize - a.fileSize);
      break;
    default:
      list.sort((a, b) => b.uploadedAt.localeCompare(a.uploadedAt));
  }

  res.json({ documents: list });
});

app.get('/api/documents/:id', (req, res) => {
  const db = getDb();
  const doc = db.documents.find((d) => d.id === req.params.id);
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  res.json({
    document: doc,
    summary: db.summaries.find((s) => s.documentId === doc.id) ?? null,
    entities: db.entities.filter((e) => e.documentId === doc.id),
    analysis: db.analyses.find((a) => a.documentId === doc.id) ?? null,
    chunksCount: db.chunks.filter((c) => c.documentId === doc.id).length,
  });
});

app.put('/api/documents/:id', (req, res) => {
  const schema = z.object({
    filename: z.string().min(1).max(160).optional(),
    category: z.string().min(1).max(80).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid document update payload.' });
    return;
  }

  const db = getDb();
  const doc = db.documents.find((d) => d.id === req.params.id);
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }

  if (parsed.data.filename) {
    doc.filename = sanitizeFilename(parsed.data.filename);
  }
  if (parsed.data.category) {
    doc.category = parsed.data.category as typeof doc.category;
  }
  doc.updatedAt = new Date().toISOString();
  saveDb(db);
  res.json({ document: doc });
});

app.delete('/api/documents/:id', (req, res) => {
  const db = getDb();
  const doc = db.documents.find((d) => d.id === req.params.id);
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }

  if (doc.filePath && isPathConfined(UPLOADS_DIR, doc.filePath) && fs.existsSync(doc.filePath)) {
    try {
      fs.unlinkSync(doc.filePath);
    } catch {
      // Ignore missing physical file
    }
  }

  db.documents = db.documents.filter((d) => d.id !== doc.id);
  db.summaries = db.summaries.filter((s) => s.documentId !== doc.id);
  db.entities = db.entities.filter((e) => e.documentId !== doc.id);
  db.analyses = db.analyses.filter((a) => a.documentId !== doc.id);
  db.chunks = db.chunks.filter((c) => c.documentId !== doc.id);
  db.processingHistory.unshift({
    id: createId('ph'),
    documentId: doc.id,
    filename: doc.filename,
    operation: 'Document Deleted',
    status: 'success',
    createdAt: new Date().toISOString(),
  });
  saveDb(db);
  res.json({ deleted: true, id: doc.id });
});

app.get('/api/documents/:id/download', (req, res) => {
  const db = getDb();
  const doc = db.documents.find((d) => d.id === req.params.id);
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  if (!isPathConfined(UPLOADS_DIR, doc.filePath) || !fs.existsSync(doc.filePath)) {
    res.status(404).json({ error: 'Stored file not found on disk.' });
    return;
  }
  res.download(doc.filePath, doc.filename);
});

app.post('/api/documents/:id/process', async (req, res) => {
  try {
    const runAi = req.body?.runAi !== false;
    const doc = req.body?.extractOnly
      ? await runDocumentProcessingAgent(req.params.id)
      : await orchestrateDocumentPipeline(req.params.id, runAi);
    res.json({ document: doc });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Processing failed.' });
  }
});

app.get('/api/documents/:id/status', (req, res) => {
  const db = getDb();
  const doc = db.documents.find((d) => d.id === req.params.id);
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  res.json({
    id: doc.id,
    processingStatus: doc.processingStatus,
    errorMessage: doc.errorMessage,
    updatedAt: doc.updatedAt,
  });
});

// AI AGENTS
const docIdSchema = z.object({ documentId: z.string().min(1) });

app.post('/api/ai/summarize', async (req, res) => {
  const parsed = docIdSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'documentId is required.' });
    return;
  }
  try {
    const summary = await runSummarizationAgent(parsed.data.documentId);
    res.json({ summary });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Summarization failed.' });
  }
});

app.post('/api/ai/classify', async (req, res) => {
  const parsed = docIdSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'documentId is required.' });
    return;
  }
  try {
    const document = await runClassificationAgent(parsed.data.documentId);
    res.json({ document });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Classification failed.' });
  }
});

app.post('/api/ai/extract', async (req, res) => {
  const parsed = docIdSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'documentId is required.' });
    return;
  }
  try {
    const entities = await runExtractionAgent(parsed.data.documentId);
    res.json({ entities });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Entity extraction failed.' });
  }
});

app.post('/api/ai/analyze', async (req, res) => {
  const parsed = docIdSchema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'documentId is required.' });
    return;
  }
  try {
    const analysis = await runAnalysisAgent(parsed.data.documentId);
    res.json({ analysis });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Document analysis failed.' });
  }
});

app.post('/api/ai/chat', async (req, res) => {
  const schema = z.object({
    question: z.string().min(2).max(2000),
    documentIds: z.array(z.string()).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Please enter a valid question.' });
    return;
  }
  try {
    const message = await runQuestionAnsweringAgent(parsed.data.question, parsed.data.documentIds);
    res.json({ message });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Assistant request failed.' });
  }
});

app.get('/api/chat/history', (_req, res) => {
  res.json({ messages: getDb().chatHistory });
});

app.delete('/api/chat/history', (_req, res) => {
  const db = getDb();
  db.chatHistory = [];
  saveDb(db);
  res.json({ cleared: true });
});

app.post('/api/ai/compare', async (req, res) => {
  const schema = z.object({
    documentIds: z.array(z.string().min(1)).min(2).max(6),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Select between 2 and 6 documents to compare.' });
    return;
  }
  try {
    const comparison = await runComparisonAgent(parsed.data.documentIds);
    res.json({ comparison });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Document comparison failed.' });
  }
});

app.get('/api/comparisons', (_req, res) => {
  res.json({ comparisons: getDb().comparisons });
});

// SEARCH
app.post('/api/search', async (req, res) => {
  const schema = z.object({
    query: z.string().min(1).max(500),
    documentIds: z.array(z.string()).optional(),
    limit: z.number().int().min(1).max(20).optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Enter a search query.' });
    return;
  }
  try {
    const results = await retrieveRelevantChunks(parsed.data.query, parsed.data.documentIds, parsed.data.limit ?? 10);
    res.json({ results });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Search failed.' });
  }
});

// REPORTS
app.post('/api/reports/generate', async (req, res) => {
  const schema = z.object({
    title: z.string().min(1).max(160),
    documentIds: z.array(z.string().min(1)).min(1),
    format: z.enum(['pdf', 'docx', 'txt']),
    sections: z.array(z.string()).default(['info', 'summary', 'classification', 'entities', 'analysis', 'comparison', 'references']),
    comparisonId: z.string().optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Provide a report title, format, and at least one document.' });
    return;
  }
  try {
    const report = await runReportGenerationAgent(parsed.data);
    res.status(201).json({ report });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Report generation failed.' });
  }
});

app.get('/api/reports', (_req, res) => {
  res.json({ reports: getDb().reports });
});

app.get('/api/reports/:id/download', (req, res) => {
  const db = getDb();
  const report = db.reports.find((r) => r.id === req.params.id);
  if (!report) {
    res.status(404).json({ error: 'Report not found.' });
    return;
  }
  const fullPath = path.resolve(REPORTS_DIR, report.fileName);
  if (!isPathConfined(REPORTS_DIR, fullPath) || !fs.existsSync(fullPath)) {
    res.status(404).json({ error: 'Generated report file not found on disk.' });
    return;
  }
  res.download(fullPath, report.fileName);
});

app.delete('/api/reports/:id', (req, res) => {
  const db = getDb();
  const report = db.reports.find((r) => r.id === req.params.id);
  if (!report) {
    res.status(404).json({ error: 'Report not found.' });
    return;
  }
  const fullPath = path.resolve(REPORTS_DIR, report.fileName);
  if (isPathConfined(REPORTS_DIR, fullPath) && fs.existsSync(fullPath)) {
    try {
      fs.unlinkSync(fullPath);
    } catch {
      // Ignore
    }
  }
  db.reports = db.reports.filter((r) => r.id !== report.id);
  saveDb(db);
  res.json({ deleted: true });
});

// HISTORY
app.get('/api/history', (_req, res) => {
  const db = getDb();
  res.json({
    processingHistory: db.processingHistory,
    aiActivity: db.aiActivity,
  });
});

// SETTINGS
app.get('/api/settings', (_req, res) => {
  const db = getDb();
  res.json({
    settings: db.settings,
    geminiConfigured: isGeminiConfigured(),
    activeModel: resolveModel(db.settings.model),
    storage: getStorageStats(),
    databaseCounts: {
      documents: db.documents.length,
      summaries: db.summaries.length,
      entities: db.entities.length,
      analyses: db.analyses.length,
      chunks: db.chunks.length,
      chatMessages: db.chatHistory.length,
      reports: db.reports.length,
      comparisons: db.comparisons.length,
    },
  });
});

app.put('/api/settings', (req, res) => {
  const schema = z.object({
    model: z.enum(['gemini-helium', 'gemini-3.5-flash-lite', 'gemini-4-hydrogen']).optional(),
    chunkSize: z.number().int().min(200).max(2000).optional(),
    chunkOverlap: z.number().int().min(0).max(400).optional(),
    autoProcessOnUpload: z.boolean().optional(),
    theme: z.enum(['light', 'dark']).optional(),
    externalAiConsentGiven: z.boolean().optional(),
  });
  const parsed = schema.safeParse(req.body);
  if (!parsed.success) {
    res.status(400).json({ error: 'Invalid settings update.' });
    return;
  }
  const db = getDb();
  db.settings = { ...db.settings, ...parsed.data };
  saveDb(db);
  res.json({ settings: db.settings });
});

app.post('/api/settings/test-connection', async (_req, res) => {
  const result = await testGeminiConnection(getDb().settings.model);
  res.json(result);
});

async function start(): Promise<void> {
  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`DocIntel server listening on http://localhost:${PORT}`);
  });
}

start().catch((err) => {
  console.error('Failed to start DocIntel server:', err);
  process.exit(1);
});
