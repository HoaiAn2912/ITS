const $ = id => document.getElementById(id);
const levels = ['Thông thoáng', 'Đông đúc', 'Đông đặc'];
const vehicleClasses = ['Xe máy', 'Ô tô con', 'Xe buýt', 'Xe tải'];
const state = {token:null, items:[], page:1, total:0, selected:null, detail:null, image:null, draft:null, dragging:false};

async function request(url, options={}) {
  const response = await fetch(url, {cache:'no-store', ...options});
  let data;
  try { data = await response.json(); } catch { throw new Error('Máy chủ trả dữ liệu không hợp lệ'); }
  if (!response.ok) throw new Error(data.error || `HTTP ${response.status}`);
  return data;
}
function notice(message='', error=false) {
  $('notice').textContent = message;
  $('notice').classList.toggle('error', error);
}
function setText(id, value) { $(id).textContent = value ?? '—'; }
function labelName(level) { return `${level} · ${levels[level] ?? 'Không xác định'}`; }

async function loadList(selectFirst=true) {
  const source = $('source').value, status = $('status').value;
  const result = await request(`/api/items?source=${source}&status=${status}&page=${state.page}`);
  state.items = result.items; state.total = result.total;
  const items = $('items'); items.replaceChildren();
  for (const row of state.items) {
    const button = document.createElement('button');
    button.type = 'button'; button.className = 'item'; button.dataset.id = row.image_id;
    const title = document.createElement('strong'); title.textContent = row.file_name;
    const sub = document.createElement('small');
    sub.textContent = `#${row.image_id} · ${row.label_source === 'manual_verified' ? 'Đã duyệt' : 'Chưa duyệt'} · mức ${row.congestion_level}`;
    button.append(title, sub); button.addEventListener('click', () => selectItem(row.image_id)); items.append(button);
  }
  setText('count', `${result.total} ảnh · ${state.items.length} ảnh trên trang`);
  setText('page', `${state.page} / ${Math.max(1, Math.ceil(result.total/result.page_size))}`);
  $('prev-page').disabled = state.page <= 1;
  $('next-page').disabled = state.page * result.page_size >= result.total;
  if (selectFirst && state.items.length) await selectItem(state.items[0].image_id);
  else if (!state.items.some(row => row.image_id === state.selected)) {
    if (state.items.length) await selectItem(state.items[0].image_id);
    else showEmpty();
  }
  else highlight();
}
function showEmpty() {
  state.selected = null; state.detail = null; state.draft = null;
  $('detail').hidden = true; $('empty').hidden = false;
  $('empty').textContent = state.total === 0 ? 'Không có ảnh trong bộ lọc này.' : 'Chọn một ảnh từ danh sách.';
}
function highlight() {
  for (const button of $('items').children) button.classList.toggle('active', Number(button.dataset.id) === state.selected);
}
async function selectItem(id) {
  notice();
  const detail = await request(`/api/item/${id}`);
  state.selected = id; state.detail = detail; state.image = null; state.draft = null;
  updateDraft();
  highlight(); $('empty').hidden = true; $('detail').hidden = false;
  setText('source-tag', detail.dataset_source === 'image_ds' ? 'DS thực tế' : detail.dataset_source);
  setText('filename', detail.file_name);
  setText('meta', `Ảnh #${detail.image_id} · ${detail.lighting_condition} · ${detail.width ?? '?'}×${detail.height ?? '?'}`);
  setText('saved-status', detail.label_source === 'manual_verified' ? 'Đã duyệt' : 'Chưa duyệt');
  setText('current-level', labelName(detail.congestion_level));
  setText('pcu', Number(detail.pcu_score).toFixed(2));
  setText('area', `${(Number(detail.bbox_area_ratio)*100).toFixed(1)}%`);
  setText('verified-by', detail.verified_by || '—');
  setText('box-count', `(${detail.boxes.length} khung)`);
  renderBoxMeta();
  $('confirmed').checked = false;
  document.querySelectorAll('input[name="level"]').forEach(input => input.checked = false);
  $('image-error').hidden = true;
  const image = new Image();
  image.onload = () => { if (state.selected === id) { state.image = image; drawImage(); } };
  image.onerror = () => { if (state.selected === id) $('image-error').hidden = false; };
  image.src = `${detail.image_url}?v=${encodeURIComponent(detail.version)}`;
}
function drawImage() {
  if (!state.image || !state.detail) return;
  const canvas = $('image'), image = state.image;
  canvas.width = image.naturalWidth; canvas.height = image.naturalHeight;
  const ctx = canvas.getContext('2d'); ctx.drawImage(image,0,0);
  const colors = ['#28e6aa','#ffce49','#56aaff','#ff7188'];
  ctx.lineWidth = Math.max(2, canvas.width/500);
  if ($('show-boxes').checked) {
    for (const box of state.detail.boxes) {
      const x = (Number(box.x_center)-Number(box.width)/2)*canvas.width;
      const y = (Number(box.y_center)-Number(box.height)/2)*canvas.height;
      const w = Number(box.width)*canvas.width, h = Number(box.height)*canvas.height;
      ctx.strokeStyle = colors[box.class_id] || '#fff'; ctx.strokeRect(x,y,w,h);
    }
  }
  if (state.draft) {
    const d = state.draft;
    ctx.strokeStyle = '#fff'; ctx.lineWidth = Math.max(3,canvas.width/350);
    ctx.setLineDash([canvas.width/120,canvas.width/180]);
    ctx.strokeRect(Math.min(d.x0,d.x1)*canvas.width,Math.min(d.y0,d.y1)*canvas.height,
                   Math.abs(d.x1-d.x0)*canvas.width,Math.abs(d.y1-d.y0)*canvas.height);
    ctx.setLineDash([]);
  }
}
function renderBoxMeta() {
  if (!state.detail) return;
  $('metrics-stale').hidden = !state.detail.metrics_stale;
  const manual = state.detail.boxes.filter(box => box.source === 'manual');
  setText('manual-boxes', manual.length ? `Khung thủ công đã lưu: ${manual.map(box => `#${box.annotation_id} ${vehicleClasses[box.class_id]}`).join(' · ')}` : 'Chưa có khung thủ công trên ảnh này.');
  setText('box-count', `(${state.detail.boxes.length} khung)`);
}
function pointOnImage(event) {
  const rect = $('image').getBoundingClientRect();
  return {x:Math.min(1,Math.max(0,(event.clientX-rect.left)/rect.width)),
          y:Math.min(1,Math.max(0,(event.clientY-rect.top)/rect.height))};
}
function updateDraft() {
  const draft = state.draft;
  const valid = draft && Math.abs(draft.x1-draft.x0) >= .002 && Math.abs(draft.y1-draft.y0) >= .002;
  $('save-box').disabled = !valid;
  setText('draft-info', valid ? `Khung nháp: ${(Math.abs(draft.x1-draft.x0)*100).toFixed(1)}% × ${(Math.abs(draft.y1-draft.y0)*100).toFixed(1)}% ảnh` : 'Chưa có khung nháp');
}
function startDraw(event) {
  if (!state.image || event.button !== 0) return;
  event.preventDefault();
  const point = pointOnImage(event);
  state.dragging = true; state.draft = {x0:point.x,y0:point.y,x1:point.x,y1:point.y};
  $('image').setPointerCapture(event.pointerId);
  updateDraft(); drawImage();
}
function moveDraw(event) {
  if (!state.dragging || !state.draft) return;
  const point = pointOnImage(event);
  state.draft.x1 = point.x; state.draft.y1 = point.y;
  updateDraft(); drawImage();
}
function endDraw(event) {
  if (!state.dragging) return;
  moveDraw(event); state.dragging = false;
  if ($('save-box').disabled) state.draft = null;
  updateDraft(); drawImage();
}
async function saveBox(event) {
  event.preventDefault();
  const d = state.draft;
  if (!d || !state.detail) return notice('Hãy kéo để vẽ khung trên ảnh.', true);
  const id = state.selected;
  const button = $('save-box'); button.disabled = true;
  try {
    const detail = await request(`/api/item/${id}/boxes`, {method:'POST',
      headers:{'Content-Type':'application/json','X-Review-Token':state.token},
      body:JSON.stringify({class_id:Number($('box-class').value),
        x_center:(d.x0+d.x1)/2,y_center:(d.y0+d.y1)/2,
        width:Math.abs(d.x1-d.x0),height:Math.abs(d.y1-d.y0),boxes_version:state.detail.boxes_version})});
    if (state.selected !== id) return;
    state.detail = detail; state.draft = null;
    updateDraft(); renderBoxMeta(); drawImage();
    notice(`Đã lưu khung ${vehicleClasses[Number($('box-class').value)]} cho ảnh #${id}.`, false);
  } catch(error) { notice(error.message, true); }
  finally { updateDraft(); }
}
async function save(event) {
  event.preventDefault();
  const selected = document.querySelector('input[name="level"]:checked');
  if (!selected) return notice('Hãy chọn mức nhãn sau khi xem ảnh.', true);
  const reviewer = $('reviewer').value.trim();
  if (!reviewer) return notice('Hãy nhập tên người duyệt.', true);
  if (!$('confirmed').checked) return notice('Hãy xác nhận đã xem ảnh.', true);
  const button = document.querySelector('.save'); button.disabled = true;
  try {
    const id = state.selected;
    await request(`/api/item/${id}`, {method:'POST',headers:{'Content-Type':'application/json','X-Review-Token':state.token},
      body:JSON.stringify({reviewer,congestion_level:Number(selected.value),confirmed:true,version:state.detail.version})});
    localStorage.setItem('its-reviewer',reviewer);
    await loadList(false);
    if (state.items.some(row => row.image_id === id)) await selectItem(id);
    notice(`Đã lưu nhãn ảnh #${id}.`);
  } catch(error) { notice(error.message, true); }
  finally { button.disabled = false; }
}

async function init() {
  try {
    state.token = (await request('/api/session')).token;
    $('reviewer').value = localStorage.getItem('its-reviewer') || '';
    await loadList();
  } catch(error) { notice(error.message, true); }
  for (const id of ['source','status']) $(id).addEventListener('change', async () => {
    state.page = 1; try { await loadList(); } catch(error) { notice(error.message, true); }
  });
  $('prev-page').addEventListener('click', async () => { state.page--; try { await loadList(); } catch(error) { notice(error.message,true); } });
  $('next-page').addEventListener('click', async () => { state.page++; try { await loadList(); } catch(error) { notice(error.message,true); } });
  $('show-boxes').addEventListener('change', drawImage);
  $('image').addEventListener('pointerdown', startDraw);
  $('image').addEventListener('pointermove', moveDraw);
  $('image').addEventListener('pointerup', endDraw);
  $('image').addEventListener('pointercancel', () => {state.dragging=false;state.draft=null;updateDraft();drawImage();});
  $('clear-box').addEventListener('click', () => {state.draft=null;updateDraft();drawImage();});
  $('box-form').addEventListener('submit', saveBox);
  $('review-form').addEventListener('submit', save);
}
init();
