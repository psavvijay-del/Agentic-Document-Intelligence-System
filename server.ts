import 'dotenv/config';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import express, { type Request, type Response, type NextFunction } from 'express';
import multer from 'multer';
import { createServer as createViteServer } from 'vite';
import {
  clearSessionCookie,
  hashPassword,
  hashToken,
  requireAuth,
  setSessionCookie,
  signJwt,
  verifyPassword,
  type AuthedRequest,
} from './server/auth.ts';
import {
  ALLOWED_EXTENSIONS,
  MAX_UPLOAD_BYTES,
  isValidEmail,
  safeResolveInsideDir,
  sanitizeFilename,
  validatePasswordStrength,
} from './server/core.ts';
import { db, logProcessing, UPLOAD_DIR } from './server/db.ts';
import { extractDocumentContent } from './server/extractor.ts';
import { isGeminiConfigured, resolveModelName } from './server/gemini.ts';
import { orchestrator } from './server/agents/orchestrator.ts';
import { retrieveRelevantChunks } from './server/agents/chatbotAgent.ts';
import { resolveReportPath } from './server/reports.ts';
import { provisionSampleDocumentsForUser } from './server/seedData.ts';

const app = express();
app.set('trust proxy', 1);
app.use(express.json({ limit: '5mb' }));
app.use(express.urlencoded({ extended: true }));

// Security headers suitable for embedded preview
app.use((_req, res, next) => {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'strict-origin-when-cross-origin');
  next();
});

// Configure multer disk storage with UUID names and extension allowlist
const storage = multer.diskStorage({
  destination: (_req, _file, cb) => {
    cb(null, UPLOAD_DIR);
  },
  filename: (_req, file, cb) => {
    const ext = path.extname(file.originalname || '').toLowerCase();
    cb(null, `${crypto.randomUUID()}${ALLOWED_EXTENSIONS.has(ext) ? ext : '.bin'}`);
  },
});

const upload = multer({
  storage,
  limits: { fileSize: MAX_UPLOAD_BYTES, files: 10 },
  fileFilter: (_req, file, cb) => {
    const ext = path.extname(file.originalname || '').toLowerCase();
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      cb(
        new Error(
          `Unsupported file format (${ext || 'unknown'}). Allowed: PDF, DOCX, TXT, CSV, XLSX, PNG, JPG, JPEG.`
        )
      );
      return;
    }
    cb(null, true);
  },
});

function serializeUser(row: Record<string, unknown>) {
  return {
    id: String(row.id),
    fullName: String(row.full_name),
    email: String(row.email),
    role: String(row.role || 'Researcher'),
    isDemo: Boolean(row.is_demo),
    createdAt: String(row.created_at),
  };
}

function serializeDocument(row: Record<string, unknown>) {
  const docId = String(row.id);
  const summary = db
    .prepare('SELECT short_summary, detailed_summary, executive_summary, key_points FROM document_summaries WHERE document_id = ?')
    .get(docId) as Record<string, string> | undefined;
  const entityCount = db
    .prepare('SELECT COUNT(*) as c FROM extracted_entities WHERE document_id = ?')
    .get(docId) as { c: number };
  const chunkCount = db
    .prepare('SELECT COUNT(*) as c FROM document_chunks WHERE document_id = ?')
    .get(docId) as { c: number };
  const analysis = db
    .prepare('SELECT key_findings_json, inconsistencies_json, missing_info_json, insights, updated_at FROM document_analyses WHERE document_id = ?')
    .get(docId) as Record<string, string> | undefined;

  return {
    id: docId,
    filename: String(row.original_filename),
    storedFilename: String(row.filename),
    fileType: String(row.file_type),
    fileSize: Number(row.file_size),
    category: String(row.category),
    classificationConfidence:
      row.classification_confidence === null || row.classification_confidence === undefined
        ? null
        : Number(row.classification_confidence),
    classificationExplanation: row.classification_explanation
      ? String(row.classification_explanation)
      : null,
    pageCount: Number(row.page_count || 1),
    processingStatus: String(row.processing_status),
    errorMessage: row.error_message ? String(row.error_message) : null,
    uploadedAt: String(row.uploaded_at),
    updatedAt: String(row.updated_at),
    entityCount: entityCount.c,
    chunkCount: chunkCount.c,
    shortSummary: summary?.short_summary || '',
    detailedSummary: summary?.detailed_summary || '',
    executiveSummary: summary?.executive_summary || '',
    keyPoints: summary?.key_points ? JSON.parse(summary.key_points) : [],
    hasAnalysis: Boolean(analysis),
    analysis: analysis
      ? {
          keyFindings: JSON.parse(analysis.key_findings_json || '[]'),
          inconsistencies: JSON.parse(analysis.inconsistencies_json || '[]'),
          missingInfo: JSON.parse(analysis.missing_info_json || '[]'),
          insights: analysis.insights || '',
          updatedAt: analysis.updated_at,
        }
      : null,
  };
}

function ensureUserSettings(userId: string) {
  db.prepare(`
    INSERT OR IGNORE INTO user_settings (
      user_id, theme, default_model, auto_process, external_ai_consent, chunk_size, notifications_enabled, updated_at
    ) VALUES (?, 'light', 'gemini-helium', 1, 1, 1100, 1, ?)
  `).run(userId, new Date().toISOString());
}

// ---------- AUTHENTICATION ROUTES ----------

app.post('/api/auth/register', (req: Request, res: Response) => {
  const fullName = String(req.body?.fullName || '').trim();
  const email = String(req.body?.email || '').trim().toLowerCase();
  const password = String(req.body?.password || '');
  const includeSamples = req.body?.includeSamples !== false;

  if (fullName.length < 2) {
    res.status(400).json({ error: 'Please enter your full name (at least 2 characters).' });
    return;
  }
  if (!isValidEmail(email)) {
    res.status(400).json({ error: 'Please enter a valid email address.' });
    return;
  }
  const pwErr = validatePasswordStrength(password);
  if (pwErr) {
    res.status(400).json({ error: pwErr });
    return;
  }

  const existing = db.prepare('SELECT id FROM users WHERE email = ?').get(email);
  if (existing) {
    res.status(409).json({ error: 'An account with this email already exists.' });
    return;
  }

  const userId = crypto.randomUUID();
  const now = new Date().toISOString();
  const passwordHash = hashPassword(password);

  db.prepare(
    'INSERT INTO users (id, full_name, email, password_hash, role, is_demo, created_at) VALUES (?, ?, ?, ?, ?, 0, ?)'
  ).run(userId, fullName, email, passwordHash, 'Researcher', now);

  ensureUserSettings(userId);
  if (includeSamples) {
    provisionSampleDocumentsForUser(userId);
  }

  const token = signJwt({ sub: userId, email, name: fullName });
  setSessionCookie(res, token, 60 * 60 * 24 * 7);

  res.status(201).json({
    token,
    user: { id: userId, fullName, email, role: 'Researcher', isDemo: false, createdAt: now },
  });
});

app.post('/api/auth/login', (req: Request, res: Response) => {
  const email = String(req.body?.email || '').trim().toLowerCase();
  const password = String(req.body?.password || '');
  const rememberMe = Boolean(req.body?.rememberMe);

  if (!isValidEmail(email) || !password) {
    res.status(400).json({ error: 'Please enter both your email address and password.' });
    return;
  }

  const row = db
    .prepare('SELECT * FROM users WHERE email = ?')
    .get(email) as Record<string, unknown> | undefined;

  if (!row || !verifyPassword(password, String(row.password_hash))) {
    res.status(401).json({ error: 'Invalid email address or password.' });
    return;
  }

  const maxAge = rememberMe ? 60 * 60 * 24 * 30 : 60 * 60 * 12;
  const user = serializeUser(row);
  const token = signJwt({ sub: user.id, email: user.email, name: user.fullName }, maxAge);
  setSessionCookie(res, token, maxAge);
  ensureUserSettings(user.id);

  res.json({ token, user });
});

app.post('/api/auth/demo', (_req: Request, res: Response) => {
  const demoEmail = 'demo.workspace@adis.local';
  let row = db
    .prepare('SELECT * FROM users WHERE email = ?')
    .get(demoEmail) as Record<string, unknown> | undefined;

  if (!row) {
    const userId = crypto.randomUUID();
    const now = new Date().toISOString();
    const randomPw = crypto.randomBytes(24).toString('hex');
    db.prepare(
      'INSERT INTO users (id, full_name, email, password_hash, role, is_demo, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)'
    ).run(userId, 'Avery Chen', demoEmail, hashPassword(randomPw), 'Lead Analyst', now);
    ensureUserSettings(userId);
    provisionSampleDocumentsForUser(userId);
    row = db.prepare('SELECT * FROM users WHERE id = ?').get(userId) as Record<string, unknown>;
  }

  const user = serializeUser(row);
  const maxAge = 60 * 60 * 24;
  const token = signJwt({ sub: user.id, email: user.email, name: user.fullName }, maxAge);
  setSessionCookie(res, token, maxAge);

  res.json({ token, user });
});

app.post('/api/auth/logout', (_req: Request, res: Response) => {
  clearSessionCookie(res);
  res.json({ success: true });
});

app.get('/api/auth/me', requireAuth, (req: AuthedRequest, res: Response) => {
  const row = db
    .prepare('SELECT * FROM users WHERE id = ?')
    .get(req.user!.id) as Record<string, unknown> | undefined;
  if (!row) {
    clearSessionCookie(res);
    res.status(401).json({ error: 'Account no longer exists.' });
    return;
  }
  ensureUserSettings(req.user!.id);
  const settings = db
    .prepare('SELECT * FROM user_settings WHERE user_id = ?')
    .get(req.user!.id) as Record<string, unknown>;
  res.json({
    user: serializeUser(row),
    settings: {
      theme: String(settings.theme || 'light'),
      defaultModel: resolveModelName(String(settings.default_model || 'gemini-helium')),
      autoProcess: Boolean(settings.auto_process),
      externalAiConsent: Boolean(settings.external_ai_consent),
      chunkSize: Number(settings.chunk_size || 1100),
      notificationsEnabled: Boolean(settings.notifications_enabled),
    },
    aiAvailable: isGeminiConfigured(),
  });
});

app.post('/api/auth/forgot-password', (req: Request, res: Response) => {
  const email = String(req.body?.email || '').trim().toLowerCase();
  if (!isValidEmail(email)) {
    res.status(400).json({ error: 'Please enter a valid email address.' });
    return;
  }
  const user = db
    .prepare('SELECT id FROM users WHERE email = ?')
    .get(email) as { id: string } | undefined;

  if (!user) {
    res.json({
      message: 'If an account matches that email, a password reset code has been created.',
    });
    return;
  }

  const rawCode = crypto.randomBytes(4).toString('hex').toUpperCase();
  const expiresAt = new Date(Date.now() + 15 * 60_000).toISOString();
  db.prepare(
    'INSERT INTO password_resets (id, user_id, token_hash, expires_at, used) VALUES (?, ?, ?, ?, 0)'
  ).run(crypto.randomUUID(), user.id, hashToken(rawCode), expiresAt);

  res.json({
    message:
      'Reset code generated (valid 15 minutes). Because outbound email is disabled in local mode, use the code shown below to complete your reset.',
    resetCode: rawCode,
  });
});

app.post('/api/auth/reset-password', (req: Request, res: Response) => {
  const email = String(req.body?.email || '').trim().toLowerCase();
  const code = String(req.body?.code || '').trim().toUpperCase();
  const newPassword = String(req.body?.newPassword || '');

  if (!isValidEmail(email) || !code) {
    res.status(400).json({ error: 'Email and reset code are required.' });
    return;
  }
  const pwErr = validatePasswordStrength(newPassword);
  if (pwErr) {
    res.status(400).json({ error: pwErr });
    return;
  }

  const user = db
    .prepare('SELECT id FROM users WHERE email = ?')
    .get(email) as { id: string } | undefined;
  if (!user) {
    res.status(400).json({ error: 'Invalid reset code or email.' });
    return;
  }

  const record = db
    .prepare(
      `SELECT id, expires_at FROM password_resets
       WHERE user_id = ? AND token_hash = ? AND used = 0
       ORDER BY expires_at DESC LIMIT 1`
    )
    .get(user.id, hashToken(code)) as { id: string; expires_at: string } | undefined;

  if (!record || new Date(record.expires_at).getTime() < Date.now()) {
    res.status(400).json({ error: 'Reset code is invalid or expired.' });
    return;
  }

  db.prepare('UPDATE users SET password_hash = ? WHERE id = ?').run(
    hashPassword(newPassword),
    user.id
  );
  db.prepare('UPDATE password_resets SET used = 1 WHERE id = ?').run(record.id);

  res.json({ message: 'Your password has been updated. Please sign in.' });
});

// ---------- DASHBOARD ROUTES ----------

app.get('/api/dashboard/stats', requireAuth, (req: AuthedRequest, res: Response) => {
  const userId = req.user!.id;
  const totalDocs = (
    db.prepare('SELECT COUNT(*) as c FROM documents WHERE user_id = ?').get(userId) as { c: number }
  ).c;
  const processedDocs = (
    db
      .prepare("SELECT COUNT(*) as c FROM documents WHERE user_id = ? AND processing_status = 'Completed'")
      .get(userId) as { c: number }
  ).c;
  const pendingDocs = (
    db
      .prepare("SELECT COUNT(*) as c FROM documents WHERE user_id = ? AND processing_status IN ('Pending', 'Processing')")
      .get(userId) as { c: number }
  ).c;
  const failedDocs = (
    db
      .prepare("SELECT COUNT(*) as c FROM documents WHERE user_id = ? AND processing_status = 'Failed'")
      .get(userId) as { c: number }
  ).c;
  const totalAiOps = (
    db.prepare('SELECT COUNT(*) as c FROM ai_activity WHERE user_id = ?').get(userId) as { c: number }
  ).c;
  const totalEntities = (
    db
      .prepare(
        `SELECT COUNT(*) as c FROM extracted_entities e
         INNER JOIN documents d ON d.id = e.document_id WHERE d.user_id = ?`
      )
      .get(userId) as { c: number }
  ).c;
  const totalReports = (
    db.prepare('SELECT COUNT(*) as c FROM reports WHERE user_id = ?').get(userId) as { c: number }
  ).c;

  const categoryRows = db
    .prepare('SELECT category as name, COUNT(*) as value FROM documents WHERE user_id = ? GROUP BY category ORDER BY value DESC')
    .all(userId) as Array<{ name: string; value: number }>;

  const statusRows = db
    .prepare('SELECT processing_status as name, COUNT(*) as value FROM documents WHERE user_id = ? GROUP BY processing_status')
    .all(userId) as Array<{ name: string; value: number }>;

  const agentRows = db
    .prepare(
      `SELECT agent_name as name, COUNT(*) as runs, ROUND(AVG(execution_time), 2) as avgSec
       FROM ai_activity WHERE user_id = ? GROUP BY agent_name ORDER BY runs DESC`
    )
    .all(userId) as Array<{ name: string; runs: number; avgSec: number }>;

  // Monthly upload activity across last 6 months from real uploaded_at timestamps
  const allDates = db
    .prepare('SELECT uploaded_at FROM documents WHERE user_id = ?')
    .all(userId) as Array<{ uploaded_at: string }>;

  const months: Array<{ key: string; month: string; uploads: number }> = [];
  const now = new Date();
  for (let i = 5; i >= 0; i--) {
    const dt = new Date(now.getFullYear(), now.getMonth() - i, 1);
    const key = `${dt.getFullYear()}-${String(dt.getMonth() + 1).padStart(2, '0')}`;
    const label = dt.toLocaleString('en-US', { month: 'short' });
    months.push({ key, month: label, uploads: 0 });
  }
  for (const row of allDates) {
    const k = String(row.uploaded_at).slice(0, 7);
    const match = months.find((m) => m.key === k);
    if (match) match.uploads += 1;
  }

  res.json({
    stats: {
      totalDocuments: totalDocs,
      processedDocuments: processedDocs,
      pendingDocuments: pendingDocs,
      failedDocuments: failedDocs,
      totalAiOperations: totalAiOps,
      totalEntities,
      totalReports,
    },
    charts: {
      categories: categoryRows,
      statuses: statusRows,
      agents: agentRows.map((a) => ({
        name: a.name.replace(' Agent', ''),
        runs: a.runs,
        avgSec: a.avgSec,
      })),
      monthlyUploads: months.map(({ month, uploads }) => ({ month, uploads })),
    },
    aiAvailable: isGeminiConfigured(),
  });
});

app.get('/api/dashboard/recent-documents', requireAuth, (req: AuthedRequest, res: Response) => {
  const rows = db
    .prepare('SELECT * FROM documents WHERE user_id = ? ORDER BY uploaded_at DESC LIMIT 6')
    .all(req.user!.id) as Array<Record<string, unknown>>;
  res.json({ documents: rows.map(serializeDocument) });
});

app.get('/api/activity', requireAuth, (req: AuthedRequest, res: Response) => {
  const processing = db
    .prepare(
      `SELECT p.*, d.original_filename FROM processing_history p
       LEFT JOIN documents d ON d.id = p.document_id
       WHERE p.user_id = ? ORDER BY p.created_at DESC LIMIT 80`
    )
    .all(req.user!.id) as Array<Record<string, unknown>>;

  const agents = db
    .prepare(
      `SELECT a.*, d.original_filename FROM ai_activity a
       LEFT JOIN documents d ON d.id = a.document_id
       WHERE a.user_id = ? ORDER BY a.created_at DESC LIMIT 120`
    )
    .all(req.user!.id) as Array<Record<string, unknown>>;

  res.json({ processing, agents });
});

// ---------- DOCUMENT ROUTES ----------

app.post(
  '/api/documents/upload',
  requireAuth,
  (req: AuthedRequest, res: Response, next: NextFunction) => {
    upload.array('files', 10)(req, res, (err) => {
      if (err) {
        res.status(400).json({ error: err.message || 'File upload validation failed.' });
        return;
      }
      next();
    });
  },
  async (req: AuthedRequest, res: Response) => {
    const files = (req.files as Express.Multer.File[]) || [];
    if (files.length === 0) {
      res.status(400).json({ error: 'Please select at least one valid document to upload.' });
      return;
    }

    const userId = req.user!.id;
    const autoProcess = String(req.body?.autoProcess ?? 'true') !== 'false';
    const created: Array<Record<string, unknown>> = [];

    for (const file of files) {
      const docId = crypto.randomUUID();
      const safeOrig = sanitizeFilename(file.originalname);
      const ext = path.extname(safeOrig).toLowerCase();
      const fileType = ext.replace('.', '').toUpperCase() || 'FILE';
      const now = new Date().toISOString();

      db.prepare(`
        INSERT INTO documents (
          id, user_id, filename, original_filename, file_type, file_size, file_path,
          category, extracted_text, page_count, processing_status, uploaded_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, 'General Documents', '', 1, 'Pending', ?, ?)
      `).run(docId, userId, file.filename, safeOrig, fileType, file.size, file.path, now, now);

      logProcessing({
        id: crypto.randomUUID(),
        userId,
        documentId: docId,
        operation: 'Document Upload',
        status: 'Completed',
      });

      // Immediately extract selectable text for non-image files so preview & keyword search work instantly
      if (!['.png', '.jpg', '.jpeg'].includes(ext)) {
        try {
          const { text, pageCount } = await extractDocumentContent(file.path, ext);
          db.prepare(
            'UPDATE documents SET extracted_text = ?, page_count = ?, updated_at = ? WHERE id = ?'
          ).run(text, pageCount, new Date().toISOString(), docId);

          // Store initial chunks for immediate search
          const { chunkTextWithPages } = await import('./server/core.ts');
          const chunks = chunkTextWithPages(text, 1100, 180);
          const ins = db.prepare(
            'INSERT INTO document_chunks (id, document_id, chunk_index, page_number, content, embedding_json) VALUES (?, ?, ?, ?, ?, NULL)'
          );
          for (const c of chunks) {
            ins.run(crypto.randomUUID(), docId, c.chunkIndex, c.pageNumber, c.content);
          }
        } catch (extractErr) {
          logProcessing({
            id: crypto.randomUUID(),
            userId,
            documentId: docId,
            operation: 'Initial Text Extraction',
            status: 'Failed',
            errorMessage: extractErr instanceof Error ? extractErr.message : 'Extraction error',
          });
        }
      }

      if (autoProcess && isGeminiConfigured()) {
        try {
          await orchestrator.ingestFull(userId, docId);
        } catch {
          // Status already recorded on document row as Failed with errorMessage
        }
      }

      const fresh = db.prepare('SELECT * FROM documents WHERE id = ?').get(docId) as Record<string, unknown>;
      created.push(serializeDocument(fresh));
    }

    res.status(201).json({
      documents: created,
      aiProcessed: autoProcess && isGeminiConfigured(),
      notice:
        autoProcess && !isGeminiConfigured()
          ? 'Files uploaded and indexed locally. Configure GEMINI_API_KEY in Settings > Secrets to run AI classification, summarization, and extraction.'
          : undefined,
    });
  }
);

app.get('/api/documents', requireAuth, (req: AuthedRequest, res: Response) => {
  const userId = req.user!.id;
  const search = String(req.query.search || '').trim().toLowerCase();
  const category = String(req.query.category || '').trim();
  const dateFrom = String(req.query.dateFrom || '').trim();
  const sort = String(req.query.sort || 'newest').trim();

  let sql = 'SELECT * FROM documents WHERE user_id = ?';
  const params: Array<string> = [userId];

  if (category && category !== 'All') {
    sql += ' AND category = ?';
    params.push(category);
  }
  if (dateFrom) {
    sql += ' AND uploaded_at >= ?';
    params.push(dateFrom);
  }
  if (search) {
    sql += ' AND (LOWER(original_filename) LIKE ? OR LOWER(category) LIKE ? OR LOWER(extracted_text) LIKE ?)';
    const like = `%${search}%`;
    params.push(like, like, like);
  }

  switch (sort) {
    case 'oldest':
      sql += ' ORDER BY uploaded_at ASC';
      break;
    case 'name_asc':
      sql += ' ORDER BY LOWER(original_filename) ASC';
      break;
    case 'size_desc':
      sql += ' ORDER BY file_size DESC';
      break;
    default:
      sql += ' ORDER BY uploaded_at DESC';
  }

  const rows = db.prepare(sql).all(...params) as Array<Record<string, unknown>>;
  res.json({ documents: rows.map(serializeDocument) });
});

app.get('/api/documents/:id', requireAuth, (req: AuthedRequest, res: Response) => {
  const row = db
    .prepare('SELECT * FROM documents WHERE id = ? AND user_id = ?')
    .get(req.params.id, req.user!.id) as Record<string, unknown> | undefined;
  if (!row) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }

  const entities = db
    .prepare('SELECT id, entity_type, entity_value, page_number FROM extracted_entities WHERE document_id = ? ORDER BY entity_type, page_number')
    .all(req.params.id);

  const history = db
    .prepare('SELECT id, operation, status, error_message, created_at FROM processing_history WHERE document_id = ? ORDER BY created_at DESC LIMIT 20')
    .all(req.params.id);

  res.json({
    document: {
      ...serializeDocument(row),
      extractedText: String(row.extracted_text || ''),
    },
    entities,
    history,
  });
});

app.put('/api/documents/:id', requireAuth, (req: AuthedRequest, res: Response) => {
  const existing = db
    .prepare('SELECT id FROM documents WHERE id = ? AND user_id = ?')
    .get(req.params.id, req.user!.id);
  if (!existing) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }

  const newName = req.body?.filename ? sanitizeFilename(String(req.body.filename)) : null;
  const newCategory = req.body?.category ? String(req.body.category).trim() : null;

  if (newName) {
    db.prepare('UPDATE documents SET original_filename = ?, updated_at = ? WHERE id = ? AND user_id = ?').run(
      newName,
      new Date().toISOString(),
      req.params.id,
      req.user!.id
    );
  }
  if (newCategory) {
    db.prepare('UPDATE documents SET category = ?, updated_at = ? WHERE id = ? AND user_id = ?').run(
      newCategory,
      new Date().toISOString(),
      req.params.id,
      req.user!.id
    );
  }

  const fresh = db.prepare('SELECT * FROM documents WHERE id = ?').get(req.params.id) as Record<string, unknown>;
  res.json({ document: serializeDocument(fresh) });
});

app.delete('/api/documents/:id', requireAuth, (req: AuthedRequest, res: Response) => {
  const row = db
    .prepare('SELECT file_path, filename FROM documents WHERE id = ? AND user_id = ?')
    .get(req.params.id, req.user!.id) as { file_path: string; filename: string } | undefined;

  if (!row) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }

  try {
    const safePath = safeResolveInsideDir(UPLOAD_DIR, path.basename(row.filename));
    if (fs.existsSync(safePath)) fs.unlinkSync(safePath);
  } catch {
    // Ignore file cleanup error
  }

  db.prepare('DELETE FROM documents WHERE id = ? AND user_id = ?').run(req.params.id, req.user!.id);
  res.json({ success: true });
});

app.get('/api/documents/:id/download', requireAuth, (req: AuthedRequest, res: Response) => {
  const row = db
    .prepare('SELECT filename, original_filename FROM documents WHERE id = ? AND user_id = ?')
    .get(req.params.id, req.user!.id) as { filename: string; original_filename: string } | undefined;
  if (!row) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  const safePath = safeResolveInsideDir(UPLOAD_DIR, path.basename(row.filename));
  if (!fs.existsSync(safePath)) {
    res.status(404).json({ error: 'Stored file not found on server.' });
    return;
  }
  res.download(safePath, sanitizeFilename(row.original_filename));
});

app.post('/api/documents/:id/process', requireAuth, async (req: AuthedRequest, res: Response) => {
  try {
    await orchestrator.ingestFull(req.user!.id, req.params.id);
    const fresh = db
      .prepare('SELECT * FROM documents WHERE id = ? AND user_id = ?')
      .get(req.params.id, req.user!.id) as Record<string, unknown>;
    res.json({ document: serializeDocument(fresh) });
  } catch (err) {
    const status = (err as { status?: number })?.status || 500;
    res.status(status).json({ error: err instanceof Error ? err.message : 'Processing failed.' });
  }
});

app.get('/api/documents/:id/status', requireAuth, (req: AuthedRequest, res: Response) => {
  const row = db
    .prepare('SELECT id, processing_status, error_message, updated_at FROM documents WHERE id = ? AND user_id = ?')
    .get(req.params.id, req.user!.id) as Record<string, unknown> | undefined;
  if (!row) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  res.json(row);
});

// ---------- AI AGENT ROUTES ----------

function loadUserDocument(userId: string, documentId: string) {
  return db
    .prepare('SELECT * FROM documents WHERE id = ? AND user_id = ?')
    .get(documentId, userId) as Record<string, unknown> | undefined;
}

app.post('/api/ai/summarize', requireAuth, async (req: AuthedRequest, res: Response) => {
  const doc = loadUserDocument(req.user!.id, String(req.body?.documentId || ''));
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  try {
    const prefs = orchestrator.getUserModelAndChunkSize(req.user!.id);
    const result = await orchestrator.summarize({
      userId: req.user!.id,
      documentId: String(doc.id),
      filename: String(doc.original_filename),
      content: String(doc.extracted_text || ''),
      model: prefs.model,
    });
    res.json({ summary: result });
  } catch (err) {
    res.status((err as { status?: number })?.status || 500).json({
      error: err instanceof Error ? err.message : 'Summarization failed.',
    });
  }
});

app.post('/api/ai/classify', requireAuth, async (req: AuthedRequest, res: Response) => {
  const doc = loadUserDocument(req.user!.id, String(req.body?.documentId || ''));
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  try {
    const prefs = orchestrator.getUserModelAndChunkSize(req.user!.id);
    const result = await orchestrator.classify({
      userId: req.user!.id,
      documentId: String(doc.id),
      filename: String(doc.original_filename),
      content: String(doc.extracted_text || ''),
      model: prefs.model,
    });
    res.json({ classification: result });
  } catch (err) {
    res.status((err as { status?: number })?.status || 500).json({
      error: err instanceof Error ? err.message : 'Classification failed.',
    });
  }
});

app.post('/api/ai/extract', requireAuth, async (req: AuthedRequest, res: Response) => {
  const doc = loadUserDocument(req.user!.id, String(req.body?.documentId || ''));
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  try {
    const prefs = orchestrator.getUserModelAndChunkSize(req.user!.id);
    const entities = await orchestrator.extractEntities({
      userId: req.user!.id,
      documentId: String(doc.id),
      filename: String(doc.original_filename),
      content: String(doc.extracted_text || ''),
      model: prefs.model,
    });
    res.json({ entities });
  } catch (err) {
    res.status((err as { status?: number })?.status || 500).json({
      error: err instanceof Error ? err.message : 'Information extraction failed.',
    });
  }
});

app.post('/api/ai/analyze', requireAuth, async (req: AuthedRequest, res: Response) => {
  const doc = loadUserDocument(req.user!.id, String(req.body?.documentId || ''));
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  try {
    const prefs = orchestrator.getUserModelAndChunkSize(req.user!.id);
    const analysis = await orchestrator.analyze({
      userId: req.user!.id,
      documentId: String(doc.id),
      filename: String(doc.original_filename),
      content: String(doc.extracted_text || ''),
      model: prefs.model,
    });
    res.json({ analysis });
  } catch (err) {
    res.status((err as { status?: number })?.status || 500).json({
      error: err instanceof Error ? err.message : 'Document analysis failed.',
    });
  }
});

app.post('/api/ai/compare', requireAuth, async (req: AuthedRequest, res: Response) => {
  const documentIds: string[] = Array.isArray(req.body?.documentIds)
    ? req.body.documentIds.map(String).slice(0, 5)
    : [];
  if (documentIds.length < 2) {
    res.status(400).json({ error: 'Please select at least two documents to compare.' });
    return;
  }

  const placeholders = documentIds.map(() => '?').join(',');
  const docs = db
    .prepare(`SELECT id, original_filename, extracted_text FROM documents WHERE user_id = ? AND id IN (${placeholders})`)
    .all(req.user!.id, ...documentIds) as Array<{ id: string; original_filename: string; extracted_text: string }>;

  if (docs.length < 2) {
    res.status(404).json({ error: 'Could not find at least two valid documents to compare.' });
    return;
  }

  try {
    const prefs = orchestrator.getUserModelAndChunkSize(req.user!.id);
    const comparison = await orchestrator.compare({
      userId: req.user!.id,
      documents: docs.map((d) => ({
        id: d.id,
        filename: d.original_filename,
        content: d.extracted_text || '',
      })),
      model: prefs.model,
    });
    res.json({ comparison, documentNames: docs.map((d) => d.original_filename) });
  } catch (err) {
    res.status((err as { status?: number })?.status || 500).json({
      error: err instanceof Error ? err.message : 'Comparison failed.',
    });
  }
});

app.get('/api/ai/chat/sessions', requireAuth, (req: AuthedRequest, res: Response) => {
  const sessions = db
    .prepare(
      `SELECT session_id, MIN(created_at) as started_at, MAX(created_at) as updated_at,
              COUNT(*) as turns, (SELECT question FROM chat_history c2 WHERE c2.session_id = chat_history.session_id AND c2.user_id = ? ORDER BY c2.created_at ASC LIMIT 1) as title
       FROM chat_history
       WHERE user_id = ?
       GROUP BY session_id
       ORDER BY updated_at DESC`
    )
    .all(req.user!.id, req.user!.id);
  res.json({ sessions });
});

app.get('/api/ai/chat/history', requireAuth, (req: AuthedRequest, res: Response) => {
  const sessionId = String(req.query.sessionId || '').trim();
  if (!sessionId) {
    res.json({ messages: [] });
    return;
  }
  const rows = db
    .prepare(
      'SELECT * FROM chat_history WHERE user_id = ? AND session_id = ? ORDER BY created_at ASC'
    )
    .all(req.user!.id, sessionId) as Array<Record<string, unknown>>;

  res.json({
    messages: rows.map((r) => ({
      id: String(r.id),
      sessionId: String(r.session_id),
      question: String(r.question),
      answer: String(r.answer),
      sources: JSON.parse(String(r.sources_json || '[]')),
      documentIds: JSON.parse(String(r.document_ids_json || '[]')),
      createdAt: String(r.created_at),
    })),
  });
});

app.delete('/api/ai/chat/history', requireAuth, (req: AuthedRequest, res: Response) => {
  const sessionId = String(req.query.sessionId || '').trim();
  if (sessionId) {
    db.prepare('DELETE FROM chat_history WHERE user_id = ? AND session_id = ?').run(
      req.user!.id,
      sessionId
    );
  } else {
    db.prepare('DELETE FROM chat_history WHERE user_id = ?').run(req.user!.id);
  }
  res.json({ success: true });
});

app.post('/api/ai/chat', requireAuth, async (req: AuthedRequest, res: Response) => {
  const question = String(req.body?.question || '').trim();
  const sessionId = String(req.body?.sessionId || crypto.randomUUID()).trim();
  const documentIds: string[] = Array.isArray(req.body?.documentIds)
    ? req.body.documentIds.map(String)
    : [];

  if (!question) {
    res.status(400).json({ error: 'Please enter a question.' });
    return;
  }

  try {
    const prefs = orchestrator.getUserModelAndChunkSize(req.user!.id);
    const result = await orchestrator.chat({
      userId: req.user!.id,
      sessionId,
      question,
      documentIds: documentIds.length > 0 ? documentIds : undefined,
      model: prefs.model,
    });
    res.json({
      id: result.messageId,
      sessionId,
      question,
      answer: result.answer,
      sources: result.sources.map(({ content: _c, ...rest }) => rest),
      createdAt: new Date().toISOString(),
    });
  } catch (err) {
    res.status((err as { status?: number })?.status || 500).json({
      error: err instanceof Error ? err.message : 'Assistant request failed.',
    });
  }
});

// ---------- SMART SEARCH ----------

app.post('/api/search', requireAuth, async (req: AuthedRequest, res: Response) => {
  const query = String(req.body?.query || '').trim();
  const mode = (['Keyword', 'Semantic', 'Hybrid'].includes(req.body?.mode)
    ? req.body.mode
    : 'Hybrid') as 'Keyword' | 'Semantic' | 'Hybrid';
  const category = String(req.body?.category || 'All').trim();
  const dateFrom = String(req.body?.dateFrom || '').trim();

  if (!query) {
    res.status(400).json({ error: 'Please enter a search query.' });
    return;
  }

  const results = await retrieveRelevantChunks({
    userId: req.user!.id,
    query,
    mode,
    category: category !== 'All' ? category : undefined,
    dateFrom: dateFrom || undefined,
    topK: 15,
  });

  db.prepare(
    'INSERT INTO search_history (id, user_id, query, search_mode, results_count, created_at) VALUES (?, ?, ?, ?, ?, ?)'
  ).run(crypto.randomUUID(), req.user!.id, query, mode, results.length, new Date().toISOString());

  res.json({
    results: results.map(({ content: _c, ...rest }) => rest),
    mode,
    semanticActive: isGeminiConfigured(),
  });
});

app.get('/api/search/history', requireAuth, (req: AuthedRequest, res: Response) => {
  const rows = db
    .prepare('SELECT id, query, search_mode, results_count, created_at FROM search_history WHERE user_id = ? ORDER BY created_at DESC LIMIT 12')
    .all(req.user!.id);
  res.json({ history: rows });
});

// ---------- ENTITIES AGGREGATE ----------

app.get('/api/entities', requireAuth, (req: AuthedRequest, res: Response) => {
  const documentId = String(req.query.documentId || '').trim();
  let sql = `
    SELECT e.id, e.document_id, e.entity_type, e.entity_value, e.page_number, d.original_filename
    FROM extracted_entities e
    INNER JOIN documents d ON d.id = e.document_id
    WHERE d.user_id = ?
  `;
  const params: Array<string> = [req.user!.id];
  if (documentId && documentId !== 'all') {
    sql += ' AND e.document_id = ?';
    params.push(documentId);
  }
  sql += ' ORDER BY d.uploaded_at DESC, e.entity_type ASC, e.page_number ASC LIMIT 400';
  const rows = db.prepare(sql).all(...params);
  res.json({ entities: rows });
});

// ---------- REPORTS ----------

app.post('/api/reports/generate', requireAuth, async (req: AuthedRequest, res: Response) => {
  const documentIds: string[] = Array.isArray(req.body?.documentIds)
    ? req.body.documentIds.map(String)
    : req.body?.documentId
      ? [String(req.body.documentId)]
      : [];
  const format = (['PDF', 'DOCX', 'TXT'].includes(String(req.body?.format || '').toUpperCase())
    ? String(req.body.format).toUpperCase()
    : 'PDF') as 'PDF' | 'DOCX' | 'TXT';
  const title = String(req.body?.title || `ADIS Intelligence Report`).trim();
  const comparisonNotes = Array.isArray(req.body?.comparisonNotes)
    ? req.body.comparisonNotes.map(String)
    : undefined;

  if (documentIds.length === 0) {
    res.status(400).json({ error: 'Please select at least one document for the report.' });
    return;
  }

  try {
    const report = await orchestrator.generateReport({
      userId: req.user!.id,
      userName: req.user!.fullName,
      documentIds,
      format,
      title,
      comparisonNotes,
    });
    res.status(201).json({ report });
  } catch (err) {
    res.status(500).json({ error: err instanceof Error ? err.message : 'Report generation failed.' });
  }
});

app.get('/api/reports', requireAuth, (req: AuthedRequest, res: Response) => {
  const rows = db
    .prepare(
      `SELECT r.id, r.title, r.report_type, r.file_size, r.document_id, r.document_ids_json, r.created_at,
              d.original_filename
       FROM reports r
       LEFT JOIN documents d ON d.id = r.document_id
       WHERE r.user_id = ?
       ORDER BY r.created_at DESC`
    )
    .all(req.user!.id) as Array<Record<string, unknown>>;

  res.json({
    reports: rows.map((r) => ({
      id: String(r.id),
      title: String(r.title),
      reportType: String(r.report_type),
      fileSize: Number(r.file_size || 0),
      documentIds: JSON.parse(String(r.document_ids_json || '[]')),
      primaryDocumentName: r.original_filename ? String(r.original_filename) : 'Multi-Document Report',
      createdAt: String(r.created_at),
    })),
  });
});

app.get('/api/reports/:id/download', requireAuth, (req: AuthedRequest, res: Response) => {
  const row = db
    .prepare('SELECT title, report_type, report_path FROM reports WHERE id = ? AND user_id = ?')
    .get(req.params.id, req.user!.id) as { title: string; report_type: string; report_path: string } | undefined;
  if (!row) {
    res.status(404).json({ error: 'Report not found.' });
    return;
  }
  const filePath = resolveReportPath(row.report_path);
  if (!fs.existsSync(filePath)) {
    res.status(404).json({ error: 'Report file is no longer available on disk.' });
    return;
  }
  const dlName = `${sanitizeFilename(row.title)}.${row.report_type.toLowerCase()}`;
  res.download(filePath, dlName);
});

app.delete('/api/reports/:id', requireAuth, (req: AuthedRequest, res: Response) => {
  const row = db
    .prepare('SELECT report_path FROM reports WHERE id = ? AND user_id = ?')
    .get(req.params.id, req.user!.id) as { report_path: string } | undefined;
  if (!row) {
    res.status(404).json({ error: 'Report not found.' });
    return;
  }
  try {
    const filePath = resolveReportPath(row.report_path);
    if (fs.existsSync(filePath)) fs.unlinkSync(filePath);
  } catch {
    // ignore missing file
  }
  db.prepare('DELETE FROM reports WHERE id = ? AND user_id = ?').run(req.params.id, req.user!.id);
  res.json({ success: true });
});

// ---------- SETTINGS ----------

app.get('/api/settings', requireAuth, (req: AuthedRequest, res: Response) => {
  ensureUserSettings(req.user!.id);
  const row = db
    .prepare('SELECT * FROM user_settings WHERE user_id = ?')
    .get(req.user!.id) as Record<string, unknown>;
  const user = db
    .prepare('SELECT * FROM users WHERE id = ?')
    .get(req.user!.id) as Record<string, unknown>;

  res.json({
    user: serializeUser(user),
    settings: {
      theme: String(row.theme || 'light'),
      defaultModel: resolveModelName(String(row.default_model || 'gemini-helium')),
      autoProcess: Boolean(row.auto_process),
      externalAiConsent: Boolean(row.external_ai_consent),
      chunkSize: Number(row.chunk_size || 1100),
      notificationsEnabled: Boolean(row.notifications_enabled),
    },
    aiAvailable: isGeminiConfigured(),
  });
});

app.put('/api/settings', requireAuth, (req: AuthedRequest, res: Response) => {
  ensureUserSettings(req.user!.id);
  const theme = req.body?.theme === 'dark' ? 'dark' : 'light';
  const defaultModel = resolveModelName(String(req.body?.defaultModel || 'gemini-helium'));
  const autoProcess = req.body?.autoProcess ? 1 : 0;
  const externalAiConsent = req.body?.externalAiConsent ? 1 : 0;
  const chunkSize = Math.max(400, Math.min(2400, Number(req.body?.chunkSize) || 1100));
  const notificationsEnabled = req.body?.notificationsEnabled ? 1 : 0;

  db.prepare(`
    UPDATE user_settings
    SET theme = ?, default_model = ?, auto_process = ?, external_ai_consent = ?,
        chunk_size = ?, notifications_enabled = ?, updated_at = ?
    WHERE user_id = ?
  `).run(
    theme,
    defaultModel,
    autoProcess,
    externalAiConsent,
    chunkSize,
    notificationsEnabled,
    new Date().toISOString(),
    req.user!.id
  );

  if (typeof req.body?.fullName === 'string' && req.body.fullName.trim().length >= 2) {
    db.prepare('UPDATE users SET full_name = ? WHERE id = ?').run(
      req.body.fullName.trim(),
      req.user!.id
    );
  }

  const user = db.prepare('SELECT * FROM users WHERE id = ?').get(req.user!.id) as Record<string, unknown>;
  res.json({
    user: serializeUser(user),
    settings: {
      theme,
      defaultModel,
      autoProcess: Boolean(autoProcess),
      externalAiConsent: Boolean(externalAiConsent),
      chunkSize,
      notificationsEnabled: Boolean(notificationsEnabled),
    },
  });
});

app.put('/api/settings/password', requireAuth, (req: AuthedRequest, res: Response) => {
  const currentPassword = String(req.body?.currentPassword || '');
  const newPassword = String(req.body?.newPassword || '');
  const pwErr = validatePasswordStrength(newPassword);
  if (pwErr) {
    res.status(400).json({ error: pwErr });
    return;
  }

  const row = db
    .prepare('SELECT password_hash, is_demo FROM users WHERE id = ?')
    .get(req.user!.id) as { password_hash: string; is_demo: number } | undefined;

  if (!row) {
    res.status(404).json({ error: 'User not found.' });
    return;
  }
  if (row.is_demo) {
    res.status(400).json({ error: 'Password changes are disabled on the shared demo workspace.' });
    return;
  }
  if (!verifyPassword(currentPassword, row.password_hash)) {
    res.status(400).json({ error: 'Current password is incorrect.' });
    return;
  }

  db.prepare('UPDATE users SET password_hash = ? WHERE id = ?').run(
    hashPassword(newPassword),
    req.user!.id
  );
  res.json({ message: 'Password updated successfully.' });
});

// Fallback for unknown API routes
app.use('/api', (_req, res) => {
  res.status(404).json({ error: 'API endpoint not found.' });
});

// Global error handler
app.use((err: Error, _req: Request, res: Response, _next: NextFunction) => {
  console.error('Server error:', err.message);
  res.status(500).json({ error: 'An internal server error occurred.' });
});

async function startServer() {
  const port = Number(process.env.PORT) || 3000;
  const isProd = process.env.NODE_ENV === 'production';

  if (!isProd) {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve('dist');
    app.use(express.static(distDir));
    app.use((_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(port, '0.0.0.0', () => {
    console.log(`ADIS Server running on http://localhost:${port}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start ADIS server:', err);
  process.exit(1);
});
