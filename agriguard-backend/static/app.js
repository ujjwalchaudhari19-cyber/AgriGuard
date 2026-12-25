'use strict';
const $ = id => document.getElementById(id);
const config = window.AG_CONFIG;
let file = null, imageUrl = '', result = null, reportText = '', reportPdf = null;
const screens = ['home', 'preview-screen', 'result-screen'];
function show(id) { screens.forEach(screen => $(screen).hidden = screen !== id); window.scrollTo(0, 0); }
function cropOf(label) { return label.startsWith('bell_pepper_') ? 'bell pepper' : label.startsWith('grapevine_') ? 'grapevine' : label.split('_')[0]; }
function friendly(label) { let crop = cropOf(label); let rest = label.slice(crop.replace(' ', '_').length + 1).replaceAll('_', ' '); return `${crop[0].toUpperCase()+crop.slice(1)} — ${rest === 'leaf' ? 'leaf' : rest}`; }
$('crops').textContent = [...new Set(config.labels.map(cropOf))].sort().map(x => x[0].toUpperCase()+x.slice(1)).join(', ') + '.';
function showError(id, message) { $(id).textContent = message; $(id).hidden = !message; }
function selectFile(candidate) {
  if (!candidate) return;
  if (!['image/jpeg','image/png','image/webp'].includes(candidate.type)) { showError('home-error','Choose a JPG, PNG or WebP photo.'); show('home'); return; }
  if (candidate.size > 8*1024*1024 || !candidate.size) { showError('home-error','Choose a photo smaller than 8 MB.'); show('home'); return; }
  showError('home-error',''); showError('preview-error',''); file = candidate;
  if (imageUrl) URL.revokeObjectURL(imageUrl); imageUrl = URL.createObjectURL(file); $('preview').src = imageUrl;
  $('file').value = ''; show('preview-screen');
}
$('file').addEventListener('change', e => selectFile(e.target.files[0]));
const drop = $('dropzone');
drop.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } });
document.querySelector('.landing-cta').addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('file').click(); } });
['dragenter','dragover'].forEach(type => drop.addEventListener(type, e => { e.preventDefault(); drop.classList.add('drag'); }));
['dragleave','drop'].forEach(type => drop.addEventListener(type, e => { e.preventDefault(); drop.classList.remove('drag'); }));
drop.addEventListener('drop', e => selectFile(e.dataTransfer.files[0]));
$('retake').addEventListener('click', () => { show('home'); $('file').click(); });
$('another').addEventListener('click', () => { result = null; file = null; if(imageUrl) URL.revokeObjectURL(imageUrl); imageUrl=''; $('report-box').hidden=true; $('report-status').textContent=''; showError('home-error',''); show('home'); });
$('analyse').addEventListener('click', async () => {
 if (!file) return; showError('preview-error',''); $('analyse').disabled = true; $('retake').disabled = true; $('loading').hidden = false;
 const controller = new AbortController(); const timer = setTimeout(() => controller.abort(), 90000);
 try { const body = new FormData(); body.append('image', file); const response = await fetch('/predict',{method:'POST',body,signal:controller.signal}); const data = await response.json(); if(!response.ok) throw new Error(); result=data; renderResult(); show('result-screen'); }
 catch (_) { showError('preview-error','Could not analyse the photo. Check your connection and try again.'); $('analyse').textContent='Retry'; }
 finally { clearTimeout(timer); $('analyse').disabled=false; $('retake').disabled=false; $('loading').hidden=true; }
});
function renderResult() {
 $('analyse').textContent='Analyse'; $('report-box').hidden=true; $('report-status').textContent=''; reportText=''; reportPdf=null;
 const cnn = result.models.find(m=>m.model==='cnn'), yolo = result.models.find(m=>m.model==='yolo');
 const score = Math.min(cnn.predictions[0].confidence,yolo.predictions[0].confidence);
 const safe = result.agreed && !result.uncertain && score>=config.thresholds.medium;
 $('result-title').textContent = safe ? friendly(result.diagnosis.label) : 'Not sure. Retake the photo or ask an expert.';
 $('result-notice').hidden = safe;
 $('result-notice').textContent = result.agreed ? 'The models agree, but the photo or confidence needs review.' : 'The models disagree. The cause cannot be determined from this result.';
 const level = score>=config.thresholds.high ? 'High' : score>=config.thresholds.medium ? 'Medium' : 'Low';
 $('confidence').className='confidence'+(safe?'':' low'); $('confidence').replaceChildren(document.createTextNode(`${safe ? level : 'Low or uncertain'} confidence `));
 const small=document.createElement('small'); small.textContent=`(CNN ${(cnn.predictions[0].confidence*100).toFixed(1)}%, YOLO ${(yolo.predictions[0].confidence*100).toFixed(1)}%)`; $('confidence').append(small);
 const issues=result.quality_issues.map(x=>x.includes('blurry')?'Photo may be blurry. Hold steady and focus on the leaf.':x.includes('dark')?'Photo may be dark. Move into daylight.':'Photo may be too bright. Avoid glare.');
 $('quality').hidden=!issues.length; $('quality').textContent=issues.join(' ');
 $('bars').replaceChildren(...cnn.predictions.map(p=>{const row=document.createElement('div');row.className='bar-row';const label=document.createElement('div');label.className='bar-label';const name=document.createElement('span');name.textContent=friendly(p.label);const pct=document.createElement('span');pct.textContent=(p.confidence*100).toFixed(1)+'%';label.append(name,pct);const track=document.createElement('div');track.className='track';const fill=document.createElement('div');fill.className='fill';fill.style.width=Math.max(0,Math.min(100,p.confidence*100))+'%';track.append(fill);row.append(label,track);return row;}));
 $('model-scores').replaceChildren(...result.models.map(m=>{const row=document.createElement('div');row.className='model-row';row.textContent=`${m.model.toUpperCase()}: ${friendly(m.predictions[0].label)} — ${(m.predictions[0].confidence*100).toFixed(1)}%`;return row;}));
 const entry=safe ? config.guidance[result.diagnosis.label] : null;
 $('symptoms').textContent=entry?.symptoms || 'Not yet verified. A photo alone cannot establish what is wrong. Compare the real leaf with advice from a local agriculture expert.';
 $('next').textContent=entry?.next_steps || 'Retake a clear, well-lit photo of one leaf. Monitor nearby plants and ask a local agriculture expert before applying treatment.';
}
$('generate-report').addEventListener('click',async()=>{
 if(!result)return; $('generate-report').disabled=true; $('report-status').textContent='Preparing report…';
 try { const models=result.models.map(m=>({model:m.model,label:m.predictions[0].label,confidence:m.predictions[0].confidence})); const controller=new AbortController();const timer=setTimeout(()=>controller.abort(),25000);let response;try{response=await fetch('/report',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({models,uncertain:result.uncertain,quality_issues:result.quality_issues}),signal:controller.signal});}finally{clearTimeout(timer)}const data=await response.json();if(!response.ok)throw new Error();reportText=data.report;reportPdf=await buildReportPdf();$('report-text').textContent=reportText;$('report-origin').textContent=data.source==='groq'?'AI-generated summary. Check it with an expert.':'Local summary. Check it with an expert.';$('report-box').hidden=false;$('report-status').textContent=data.source==='groq'?'Groq report ready.':'Groq is unavailable; a basic local report is ready.'; }
 catch(_){$('report-status').textContent='Report service unavailable. Please try again; your analysis is still shown above.';}
 finally{$('generate-report').disabled=false;}
});
function downloadPdf() {
 const url=URL.createObjectURL(reportPdf);const link=document.createElement('a');link.href=url;link.download='agriguard-report.pdf';link.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
}
$('download').addEventListener('click',()=>{if(reportPdf) downloadPdf();});
$('share').addEventListener('click',async()=>{
 if(!reportPdf)return;
 const attachment=new File([reportPdf],'agriguard-report.pdf',{type:'application/pdf'});
 if(navigator.share && navigator.canShare && navigator.canShare({files:[attachment]})){
  try{await navigator.share({files:[attachment],title:'AgriGuard analysis report',text:'AgriGuard crop analysis report'});$('report-status').textContent='Choose WhatsApp from the share menu to send the PDF.';}catch(error){if(error.name!=='AbortError')$('report-status').textContent='Could not open the share menu. Download the PDF and attach it in WhatsApp.';}
 }else{
  downloadPdf();const popup=window.open('https://wa.me/?text='+encodeURIComponent('AgriGuard analysis report — I will attach the PDF.'),'_blank','noopener,noreferrer');
  $('report-status').textContent='PDF downloaded. Attach agriguard-report.pdf in WhatsApp. If WhatsApp did not open, open it manually.';
 }
});
async function buildReportPdf(){
 const pages=[];let canvas,ctx,y;const width=1240,height=1754, margin=72, bottom=1650;
 function page(first=false){canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;ctx=canvas.getContext('2d');ctx.fillStyle='#fff';ctx.fillRect(0,0,width,height);ctx.fillStyle='#1F2A1F';ctx.font='bold 38px sans-serif';ctx.fillText(first?'AgriGuard — analysis report':'AgriGuard — continued',margin,75);ctx.font='22px sans-serif';ctx.fillStyle='#55605A';ctx.fillText(new Date().toLocaleString(),margin,115);ctx.fillStyle='#1F2A1F';y=155;pages.push(canvas);}
 function line(text, size=25, bold=false){ctx.font=(bold?'bold ':'')+size+'px sans-serif';if(y+size+14>bottom){page();ctx.font=(bold?'bold ':'')+size+'px sans-serif';}ctx.fillText(text,margin,y);y+=size+14;}
 function paragraph(text){ctx.font='25px sans-serif';for(const raw of text.split('\n')){if(!raw.trim()){y+=16;continue;}let current='';for(const word of raw.split(/\s+/)){const next=current?current+' '+word:word;if(ctx.measureText(next).width>width-2*margin&&current){line(current);current=word;ctx.font='25px sans-serif';}else current=next;}if(current)line(current);}}
 page(true);const image=new Image();image.src=imageUrl;await image.decode();const scale=Math.min(500/image.width,300/image.height);ctx.drawImage(image,margin,y,image.width*scale,image.height*scale);y+=365;
 line('Assessment',30,true);paragraph(result.agreed?(result.uncertain?'Models agree, but the result is uncertain: ':'Models agree on a possible match: ')+friendly(result.diagnosis.label):'The models disagree. No diagnosis can be confirmed from this image.');
 line('Model findings',30,true);for(const model of result.models){paragraph(`${model.model.toUpperCase()}: ${friendly(model.predictions[0].label)} — ${(model.predictions[0].confidence*100).toFixed(1)}% model score`);}
 const cnn=result.models.find(m=>m.model==='cnn');paragraph('CNN top three: '+cnn.predictions.map(p=>`${friendly(p.label)} (${(p.confidence*100).toFixed(1)}%)`).join('; '));
 line('Photo quality',30,true);paragraph(result.quality_issues.length?result.quality_issues.join(' '):'Automated checks did not flag blur or brightness. This does not guarantee photo quality.');
 line('Report',30,true);paragraph(reportText);line('Important',30,true);paragraph('This is a guide, not a confirmed diagnosis. Model scores are not calibrated probabilities. Consult a local agriculture expert before treatment.');
 const images=await Promise.all(pages.map(page=>new Promise((resolve,reject)=>page.toBlob(blob=>blob?resolve(blob.arrayBuffer()):reject(new Error('PDF image failed')),'image/jpeg',.9))));
 const encoder=new TextEncoder(),chunks=[];let length=0;const offsets=[0];const add=value=>{const bytes=typeof value==='string'?encoder.encode(value):value;chunks.push(bytes);length+=bytes.length;};const obj=(id,body)=>{offsets[id]=length;add(`${id} 0 obj\n${body}\nendobj\n`);};
 add('%PDF-1.4\n');obj(1,'<< /Type /Catalog /Pages 2 0 R >>');const kids=images.map((_,i)=>`${3+i*3} 0 R`).join(' ');obj(2,`<< /Type /Pages /Kids [${kids}] /Count ${images.length} >>`);
 for(let i=0;i<images.length;i++){const pageId=3+i*3,imageId=pageId+1,streamId=pageId+2;obj(pageId,`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /XObject << /Im0 ${imageId} 0 R >> >> /Contents ${streamId} 0 R >>`);const bytes=new Uint8Array(images[i]);offsets[imageId]=length;add(`${imageId} 0 obj\n<< /Type /XObject /Subtype /Image /Width ${width} /Height ${height} /ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /DCTDecode /Length ${bytes.length} >>\nstream\n`);add(bytes);add('\nendstream\nendobj\n');const stream='q 595 0 0 842 0 0 cm /Im0 Do Q';obj(streamId,`<< /Length ${stream.length} >>\nstream\n${stream}\nendstream`);}
 const xref=length,count=3+images.length*3;add(`xref\n0 ${count}\n0000000000 65535 f \n`);for(let i=1;i<count;i++)add(String(offsets[i]).padStart(10,'0')+' 00000 n \n');add(`trailer\n<< /Size ${count} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF`);return new Blob(chunks,{type:'application/pdf'});
}
