// Prints tools/cv/cv.html to a one-page A4 PDF with headless Edge.
// usage: node tools/cv/make-cv.mjs <out.pdf>
import { spawnSync } from 'node:child_process';
import { mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const EDGE = 'C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe';
const here = dirname(fileURLToPath(import.meta.url));
const out = resolve(process.argv[2] || 'cv.pdf');
const r = spawnSync(EDGE, ['--headless=new', '--no-first-run', '--no-pdf-header-footer', '--virtual-time-budget=8000',
  `--user-data-dir=${mkdtempSync(join(tmpdir(), 'cv-'))}`, `--print-to-pdf=${out}`, pathToFileURL(join(here, 'cv.html')).href], { stdio: 'inherit' });
process.exit(r.status ?? 1);
