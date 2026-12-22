/* Makes the small pages behind "Copy link" and the sitemap. Run it after adding a project or photo with a slug:
     node tools/make-share-pages.mjs
   Each page (work/<slug>/ or photo/<slug>/) shows its own picture and title in WhatsApp, Facebook and LinkedIn,
   then takes the visitor straight to that item on the site. */
import { readFileSync, writeFileSync, mkdirSync, existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
const ROOT = fileURLToPath(new URL('../', import.meta.url));
const SITE = 'https://msishuvo10.github.io/sayedulislamshuvo/';          // change this when the site gets its own domain
const html = readFileSync(ROOT + 'index.html', 'utf8');
const list = name => {
  const m = html.match(new RegExp(`const ${name} = (\\[[\\s\\S]*?\\n\\])`));
  if(!m) throw new Error(name + ' not found in index.html');
  return new Function('return ' + m[1])().filter(x => !x.sample);
};
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&':'&amp;', '<':'&lt;', '>':'&gt;', '"':'&quot;' }[c]));
const cut = s => s.length > 200 ? s.slice(0, 197).replace(/\s+\S*$/, '') + '…' : s;
const items = [
  ...list('portfolioData').map(p => ({ dir:'work', hash:'portfolio', id:p.id, slug:p.slug, title:p.title, img:p.thumb, text:p.overview })),
  ...list('galleryData').map(g => ({ dir:'photo', hash:'gallery', id:g.id, slug:g.slug, title:g.title, img:g.src, text:g.story ? g.story[0][0] : `Photograph by Sayedul Islam Shuvo.${g.contest ? ' Selected: ' + g.contest + '.' : ''}` })),
].filter(x => x.slug);
const seen = new Set();
for(const x of items){
  const key = x.dir + '/' + x.slug;
  if(!/^[a-z0-9-]+$/.test(x.slug)) throw new Error(`slug "${x.slug}": use only small letters, numbers and -`);
  if(seen.has(key)) throw new Error('slug used twice: ' + key);
  seen.add(key);
  if(x.img && !/^https?:/.test(x.img) && !existsSync(ROOT + x.img)) throw new Error('picture not found: ' + x.img);
  const url = SITE + key + '/', img = /^https?:/.test(x.img || '') ? x.img : SITE + (x.img || 'og-image.jpg'), to = `../../#${x.hash}/${x.id}`;
  mkdirSync(ROOT + key, { recursive:true });
  writeFileSync(ROOT + key + '/index.html', `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>${esc(x.title)} — Sayedul Islam Shuvo</title>
<meta name="description" content="${esc(cut(x.text))}">
<meta name="robots" content="noindex, follow">
<meta property="og:type" content="website">
<meta property="og:url" content="${url}">
<meta property="og:title" content="${esc(x.title)} — Sayedul Islam Shuvo">
<meta property="og:description" content="${esc(cut(x.text))}">
<meta property="og:image" content="${esc(img)}">
<meta name="twitter:card" content="summary_large_image">
<script>location.replace(${JSON.stringify(to)});</script>
<style>body{ margin:0; min-height:100vh; display:grid; place-items:center; background:#060911; color:#f2f5fb; font-family:sans-serif; } a{ color:#4f8ff7; }</style>
</head>
<body><p>Opening <a href="${to}">${esc(x.title)}</a>…</p></body>
</html>
`);
  console.log(key + '/');
}
const pics = items.filter(x => x.img && !/^https?:/.test(x.img)).map(x => `    <image:image><image:loc>${SITE}${x.img}</image:loc></image:image>`).join('\n');
writeFileSync(ROOT + 'sitemap.xml', `<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" xmlns:image="http://www.google.com/schemas/sitemap-image/1.1">
  <url>
    <loc>${SITE}</loc>
    <lastmod>${new Date().toISOString().slice(0, 10)}</lastmod>
${pics}
  </url>
</urlset>
`);
console.log('sitemap.xml');
