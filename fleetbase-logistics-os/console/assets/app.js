/* Fleetbase Dispatch Console — dependency-free SPA over the Fleetbase REST API (v1).
 * Live mode: set API host + secret key in Settings (stored only in this browser).
 * Demo mode: realistic generated data so the console can be explored without a backend. */
(() => {
'use strict';
const $ = s => document.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const store = { get(k, d){ try{ const v = localStorage.getItem('fbx.'+k); return v===null ? d : JSON.parse(v); }catch(e){ return d; } },
                set(k, v){ try{ localStorage.setItem('fbx.'+k, JSON.stringify(v)); }catch(e){} } };
const STATUS = ['created','dispatched','enroute','completed','canceled'];
const STATUS_COLOR = {created:'#8a8f99',dispatched:'#3b6cf6',enroute:'#ff5a1f',driver_enroute:'#ff5a1f',started:'#ff5a1f',completed:'#1f9d63',canceled:'#d33a3a'};
const normStatus = s => ({driver_enroute:'enroute',started:'enroute',pickup_ready:'dispatched',dispatched:'dispatched'}[s] || s || 'created');

/* ---------------- data layer ---------------- */
const cfg = { host: '', key: store.get('key',''), demo: store.get('demo', true) };
let DB = { orders:[], drivers:[], vehicles:[], places:[] };

async function loadConfig(){
  try{ const r = await fetch('fleetbase.config.json', {cache:'no-store'}); if(r.ok){ const j = await r.json(); cfg.host = j.API_HOST || ''; } }catch(e){}
  cfg.host = store.get('host', cfg.host || 'http://localhost:8000');
}
async function api(path, opts={}){
  const r = await fetch(cfg.host.replace(/\/$/,'') + '/v1/' + path, {
    method: opts.method || 'GET',
    headers: {'Accept':'application/json','Content-Type':'application/json','Authorization':'Bearer '+cfg.key},
    body: opts.body ? JSON.stringify(opts.body) : undefined
  });
  const txt = await r.text(); let data = null; try{ data = txt ? JSON.parse(txt) : null; }catch(e){}
  if(!r.ok) throw new Error((data && (data.error || data.message || (data.errors||[]).join?.(', '))) || ('HTTP '+r.status));
  return data;
}
const ll = o => {
  if(!o) return null;
  const loc = o.location || o;
  if(loc && Array.isArray(loc.coordinates)) return [+loc.coordinates[1], +loc.coordinates[0]];
  if(o.latitude != null && o.longitude != null) return [+o.latitude, +o.longitude];
  return null;
};
function normOrder(o){
  const p = o.payload || {};
  return { id:o.id||o.public_id, ref:o.tracking_number?.tracking_number || o.tracking || o.public_id || o.id, status:normStatus(o.status),
    pickup:p.pickup||o.pickup||{}, dropoff:p.dropoff||o.dropoff||{}, driver:o.driver_assigned?.id || o.driver_assigned || o.driver || null,
    created:o.created_at || new Date().toISOString(), eta:o.eta || null, notes:o.notes||'', items:(p.entities||[]).length || o.items || 1, customer:o.customer?.name || o.customer || '' };
}
async function refresh(){
  if(cfg.demo){ if(!DB.orders.length) DB = demoData(); return; }
  const [orders, drivers, vehicles, places] = await Promise.all(['orders?limit=100&sort=-created_at','drivers?limit=100','vehicles?limit=100','places?limit=100'].map(p => api(p).catch(e => { toast(p.split('?')[0]+': '+e.message); return []; })));
  const arr = x => Array.isArray(x) ? x : (x && (x.data || x.orders || x.drivers || x.vehicles || x.places)) || [];
  DB.orders = arr(orders).map(normOrder);
  DB.drivers = arr(drivers).map(d => ({ id:d.id||d.public_id, name:d.name||'Driver', phone:d.phone||'', online:!!d.online, status:d.status||(d.online?'online':'offline'), pos:ll(d), vehicle:d.vehicle?.id||d.vehicle||null, rating:d.rating||null }));
  DB.vehicles = arr(vehicles).map(v => ({ id:v.id||v.public_id, name:v.name || [v.make,v.model].filter(Boolean).join(' ') || 'Vehicle', plate:v.plate_number||'', type:v.type||'', status:v.status||'active', driver:v.driver?.id||null }));
  DB.places = arr(places).map(p => ({ id:p.id||p.public_id, name:p.name||p.street1||'Place', street:[p.street1,p.city,p.country].filter(Boolean).join(', '), pos:ll(p), type:p.type||'' }));
}

/* ---------------- demo dataset (Karachi) ---------------- */
function demoData(){
  let seed = 42; const rnd = () => (seed = (seed*16807) % 2147483647) / 2147483647;
  const pick = a => a[Math.floor(rnd()*a.length)];
  const C = [24.8607, 67.0011];
  const near = (k=0.09) => [C[0] + (rnd()-.5)*k*1.2, C[1] + (rnd()-.5)*k*1.8];
  const areas = ['Clifton','Saddar','Gulshan-e-Iqbal','DHA Phase 6','Korangi Industrial','SITE Area','North Nazimabad','PECHS','Tariq Road','Port Qasim','Malir','Gulistan-e-Jauhar'];
  const names = ['Ali Raza','Bilal Ahmed','Hamza Khan','Usman Tariq','Faisal Iqbal','Sana Malik','Imran Shah','Kashif Ali','Zain Abbas','Noman Javed','Ayesha Noor','Saad Qureshi'];
  const customers = ['Metro Cash & Carry','Imtiaz Supermarket','Naheed','Chase Up','Daraz Hub','Foodpanda Kitchen','Al-Fatah','Agha\'s','Springs Mart','Carrefour'];
  const places = areas.map((a,i) => ({ id:'place_'+(1000+i), name:(i<3?'Warehouse ':'Hub ')+a, street:a+', Karachi, PK', pos:near(0.14), type:i<3?'warehouse':'hub' }));
  const MODELS = [['Suzuki Ravi','van'],['Shehzore Pickup','truck'],['Honda CD-70','bike'],['Isuzu NKR','truck'],['Toyota Hiace','van']];
  const vehicles = names.map((n,i) => { const [mdl,typ] = pick(MODELS); return { id:'vehicle_'+(200+i), name:mdl, plate:'K'+pick(['HA','JB','LE','MN'])+'-'+(1000+Math.floor(rnd()*8999)), type:typ, status:i===11?'maintenance':'active', driver:'driver_'+(300+i) }; });
  const drivers = names.map((n,i) => ({ id:'driver_'+(300+i), name:n, phone:'+92 3'+Math.floor(rnd()*5)+Math.floor(10+rnd()*89)+' '+Math.floor(1000000+rnd()*8999999), online:i<9, status:i<9?'online':'offline', pos:near(0.12), vehicle:'vehicle_'+(200+i), rating:(4.2+rnd()*.8).toFixed(1) }));
  const now = Date.now(); const orders = [];
  for(let i=0;i<64;i++){
    const st = i<10?'created': i<20?'dispatched': i<31?'enroute': i<58?'completed':'canceled';
    const pu = pick(places), dp = { name:pick(customers), street1:pick(areas)+', Karachi', ...(([a,b])=>({latitude:a,longitude:b}))(near(0.16)) };
    const created = new Date(now - (i<31 ? rnd()*6 : 6 + rnd()*40) * 3600e3);
    orders.push({ id:'order_'+(5000+i), ref:'FLB'+(843100+i*7), status:st,
      pickup:{name:pu.name, street1:pu.street, latitude:pu.pos[0], longitude:pu.pos[1]}, dropoff:dp,
      driver: st==='created'||st==='canceled' ? null : drivers[i%9].id, created:created.toISOString(),
      eta: st==='enroute'||st==='dispatched' ? new Date(now + (10+rnd()*70)*60e3).toISOString() : null,
      notes:'', items:1+Math.floor(rnd()*6), customer:dp.name, onTime: st==='completed' ? rnd()>0.13 : null });
  }
  orders.sort((a,b)=>new Date(b.created)-new Date(a.created));
  return { orders, drivers, vehicles, places };
}

/* ---------------- helpers ---------------- */
function toast(m){ const t=$('#toast'); t.textContent=m; t.classList.add('on'); clearTimeout(t._t); t._t=setTimeout(()=>t.classList.remove('on'),2600); }
const pill = s => `<span class="pill st-${esc(s)}">${esc(String(s).replace('_',' ').replace('enroute','en route'))}</span>`;
const ago = d => { const m=Math.round((Date.now()-new Date(d))/60000); return m<1?'just now':m<60?m+' min ago':m<1440?Math.round(m/60)+' h ago':Math.round(m/1440)+' d ago'; };
const inMin = d => { const m=Math.round((new Date(d)-Date.now())/60000); return m<=0?'due':m+' min'; };
const driverName = id => DB.drivers.find(d=>d.id===id)?.name || '—';
const initials = n => n.split(' ').map(x=>x[0]).slice(0,2).join('').toUpperCase();
const placeLabel = p => esc(p?.name || p?.street1 || p?.street || '—');
let maps = [];
function makeMap(el){
  maps.forEach(m=>m.remove()); maps=[];
  if(!window.L) { el.innerHTML='<div class="empty">Map library could not load (offline?).</div>'; return null; }
  const m = L.map(el,{zoomControl:true,attributionControl:true}).setView([24.8607,67.0611], 11);
  L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',{maxZoom:19,attribution:'&copy; OpenStreetMap &copy; CARTO'}).addTo(m);
  maps.push(m); return m;
}
const pinIcon = color => L.divIcon({className:'',html:`<div class="pin" style="background:${color}"></div>`,iconSize:[14,14],iconAnchor:[7,7]});
function fit(m, pts){ const v=pts.filter(Boolean); if(v.length>1) m.fitBounds(v,{padding:[30,30]}); else if(v.length) m.setView(v[0],13); }

/* ---------------- views ---------------- */
function head(t, sub, actions=''){ return `<div class="head"><div><h1>${t}</h1><p>${sub}</p></div><div class="row">${actions}</div></div>`; }
function demoBanner(){ return cfg.demo ? `<div class="banner"><span><b>Demo mode.</b> You're looking at generated data. Connect your Fleetbase API in Settings to go live.</span><a class="btn sm" href="#/settings">Connect API</a></div>` : ''; }

function vDashboard(){
  const O=DB.orders, by=s=>O.filter(o=>o.status===s).length;
  const active=by('dispatched')+by('enroute'), done=O.filter(o=>o.status==='completed');
  const onTime = done.length ? Math.round(100*done.filter(o=>o.onTime!==false).length/done.length) : null;
  const online=DB.drivers.filter(d=>d.online).length;
  const busy=new Set(O.filter(o=>['dispatched','enroute'].includes(o.status)).map(o=>o.driver)).size;
  const max=Math.max(1,...STATUS.map(by));
  const hours=Array.from({length:12},(_,i)=>{ const h0=Date.now()-(11-i)*3600e3; return O.filter(o=>{const t=new Date(o.created).getTime(); return t>h0-3600e3&&t<=h0;}).length; });
  const hmax=Math.max(1,...hours);
  $('#view').innerHTML = demoBanner() + head('Today on the road', new Date().toLocaleDateString([], {weekday:'long', day:'numeric', month:'long'}), `<button class="btn primary" data-act="new-order">+ New order</button>`) + `
  <div class="kpis">
    <div class="card kpi hl"><div class="l">Active deliveries</div><div class="v">${active}</div><div class="d">${by('enroute')} en route · ${by('dispatched')} dispatched</div></div>
    <div class="card kpi"><div class="l">Awaiting dispatch</div><div class="v" style="color:var(--accent)">${by('created')}</div><div class="d">unassigned orders</div></div>
    <div class="card kpi"><div class="l">Completed</div><div class="v">${done.length}</div><div class="d">${by('canceled')} canceled</div></div>
    <div class="card kpi"><div class="l">On-time rate</div><div class="v">${onTime==null?'—':onTime+'%'}</div><div class="d">of completed orders</div></div>
    <div class="card kpi"><div class="l">Drivers online</div><div class="v">${online}<span class="muted" style="font-size:18px">/${DB.drivers.length}</span></div><div class="d">${busy} on a job · ${Math.max(0,online-busy)} free</div></div>
  </div>
  <div class="split">
    <div class="card"><h3>Live map</h3><div class="map" id="map"></div></div>
    <div style="display:grid;gap:14px;align-content:start">
      <div class="card"><h3>Orders by status</h3><div class="bars">${STATUS.map(s=>`<div class="b"><span style="text-transform:capitalize">${s==='enroute'?'en route':s}</span><div class="track"><span style="width:${by(s)/max*100}%;background:${STATUS_COLOR[s]}"></span></div><span class="mono">${by(s)}</span></div>`).join('')}</div></div>
      <div class="card"><h3>Orders created · last 12 h</h3><div style="display:flex;align-items:flex-end;gap:5px;height:90px">${hours.map((n,i)=>`<div title="${n} orders" style="flex:1;height:${Math.max(4,n/hmax*100)}%;background:${i===11?'var(--accent)':'var(--navy)'};border-radius:5px 5px 2px 2px;opacity:${i===11?1:.85}"></div>`).join('')}</div><div class="row muted mono" style="justify-content:space-between;font-size:11px;margin-top:6px"><span>-12h</span><span>now</span></div></div>
    </div>
  </div>
  <div class="split" style="margin-top:14px">
    <div class="card tbl"><div style="padding:16px 18px 6px"><h3>Needs attention</h3></div>${ordersTable(O.filter(o=>o.status==='created').slice(0,6), true)}</div>
    <div class="card"><h3>Activity</h3><div class="feed">${O.slice(0,14).map(o=>`<div class="it" data-order="${esc(o.id)}" style="cursor:pointer"><span class="dot" style="background:${STATUS_COLOR[o.status]}"></span><div><b>${esc(o.ref)}</b> <span class="muted">→ ${placeLabel(o.dropoff)}</span><div class="muted" style="font-size:12px">${o.driver?esc(driverName(o.driver)):'unassigned'} · ${ago(o.created)}</div></div>${pill(o.status)}</div>`).join('')||'<div class="empty">No orders yet</div>'}</div></div>
  </div>`;
  const m = makeMap($('#map')); if(!m) return;
  const pts=[];
  DB.drivers.filter(d=>d.pos).forEach(d=>{ pts.push(d.pos); L.marker(d.pos,{icon:pinIcon(d.online?'#1b2240':'#b9bcc4')}).addTo(m).bindPopup(`<b>${esc(d.name)}</b><br>${d.online?'Online':'Offline'}`); });
  O.filter(o=>o.status==='enroute'||o.status==='dispatched').forEach(o=>{ const a=ll(o.pickup), b=ll(o.dropoff); if(a&&b){ L.polyline([a,b],{color:STATUS_COLOR[o.status],weight:3,opacity:.7,dashArray:o.status==='dispatched'?'6 6':null}).addTo(m); L.marker(b,{icon:pinIcon(STATUS_COLOR[o.status])}).addTo(m).bindPopup(`<b>${esc(o.ref)}</b><br>${placeLabel(o.dropoff)}`); pts.push(a,b);} });
  fit(m, pts);
}
function ordersTable(list, compact=false){
  if(!list.length) return '<div class="empty">Nothing here 🎉</div>';
  return `<table><thead><tr><th>Order</th><th>Pickup</th><th>Drop-off</th>${compact?'':'<th>Driver</th><th>ETA</th>'}<th>Created</th><th>Status</th></tr></thead><tbody>${list.map(o=>`<tr data-order="${esc(o.id)}"><td class="mono"><b>${esc(o.ref)}</b></td><td>${placeLabel(o.pickup)}</td><td>${placeLabel(o.dropoff)}</td>${compact?'':`<td>${o.driver?esc(driverName(o.driver)):'<span class="muted">unassigned</span>'}</td><td class="mono">${o.eta?inMin(o.eta):'—'}</td>`}<td class="muted">${ago(o.created)}</td><td>${pill(o.status)}</td></tr>`).join('')}</tbody></table>`;
}
let oFilter='all', oQuery='';
function vOrders(){
  const list=DB.orders.filter(o=>(oFilter==='all'||o.status===oFilter)&&(o.ref+' '+placeLabel(o.pickup)+' '+placeLabel(o.dropoff)+' '+driverName(o.driver)).toLowerCase().includes(oQuery.toLowerCase()));
  $('#view').innerHTML = demoBanner() + head('Orders', `${DB.orders.length} orders`, `<input class="search" id="oq" placeholder="Search ref, place, driver…" value="${esc(oQuery)}"><button class="btn primary" data-act="new-order">+ New order</button>`) +
  `<div class="filters" style="margin-bottom:14px">${['all',...STATUS].map(s=>`<button class="${oFilter===s?'on':''}" data-of="${s}">${s==='enroute'?'En route':s[0].toUpperCase()+s.slice(1)} <span class="mono">${s==='all'?DB.orders.length:DB.orders.filter(o=>o.status===s).length}</span></button>`).join('')}</div>
  <div class="card tbl">${ordersTable(list)}</div>`;
  const q=$('#oq'); q.oninput=e=>{ oQuery=e.target.value; vOrders(); const n=$('#oq'); n.focus(); n.setSelectionRange(n.value.length,n.value.length); };
}
function vFleet(){
  const jobs=id=>DB.orders.filter(o=>o.driver===id&&['dispatched','enroute'].includes(o.status)).length;
  $('#view').innerHTML = demoBanner() + head('Fleet', `${DB.drivers.length} drivers · ${DB.vehicles.length} vehicles`) +
  `<div class="split"><div class="cards3" style="grid-template-columns:repeat(2,1fr);align-content:start">${DB.drivers.map(d=>{ const v=DB.vehicles.find(x=>x.id===d.vehicle); return `<div class="card ent"><div class="t"><div class="row"><div class="avatar">${initials(d.name)}</div><div><b>${esc(d.name)}</b><div class="muted mono" style="font-size:12px">${esc(d.phone)}</div></div></div>${pill(d.online?'online':'offline')}</div><div class="row muted" style="font-size:12.5px;justify-content:space-between"><span>${v?esc(v.name)+' · <span class="mono">'+esc(v.plate)+'</span>':'No vehicle'}</span><span>${jobs(d.id)} active${d.rating?' · ★ '+d.rating:''}</span></div></div>`; }).join('')||'<div class="empty">No drivers</div>'}</div>
  <div class="card"><h3>Driver positions</h3><div class="map tall" id="map"></div></div></div>
  <div class="card tbl" style="margin-top:14px"><div style="padding:16px 18px 6px"><h3>Vehicles</h3></div><table><thead><tr><th>Vehicle</th><th>Plate</th><th>Type</th><th>Driver</th><th>Status</th></tr></thead><tbody>${DB.vehicles.map(v=>`<tr><td><b>${esc(v.name)}</b></td><td class="mono">${esc(v.plate)}</td><td style="text-transform:capitalize">${esc(v.type)}</td><td>${esc(driverName(v.driver))}</td><td>${pill(v.status==='active'?'completed':'created').replace(/>[^<]+</,'>'+esc(v.status)+'<')}</td></tr>`).join('')}</tbody></table></div>`;
  const m=makeMap($('#map')); if(!m) return; const pts=[];
  DB.drivers.filter(d=>d.pos).forEach(d=>{ pts.push(d.pos); L.marker(d.pos,{icon:pinIcon(d.online?'#1b2240':'#b9bcc4')}).addTo(m).bindTooltip(esc(d.name)); }); fit(m,pts);
}
function vPlaces(){
  $('#view').innerHTML = demoBanner() + head('Places', `${DB.places.length} saved locations`) +
  `<div class="split"><div class="card"><div class="map tall" id="map"></div></div><div class="card tbl"><table><thead><tr><th>Name</th><th>Address</th><th>Type</th></tr></thead><tbody>${DB.places.map(p=>`<tr data-place="${esc(p.id)}"><td><b>${esc(p.name)}</b></td><td class="muted">${esc(p.street)}</td><td style="text-transform:capitalize">${esc(p.type||'—')}</td></tr>`).join('')}</tbody></table></div></div>`;
  const m=makeMap($('#map')); if(!m) return; const pts=[], mk={};
  DB.places.filter(p=>p.pos).forEach(p=>{ pts.push(p.pos); mk[p.id]=L.marker(p.pos,{icon:pinIcon(p.type==='warehouse'?'#ff5a1f':'#1b2240')}).addTo(m).bindPopup(`<b>${esc(p.name)}</b><br>${esc(p.street)}`); }); fit(m,pts);
  $('#view').querySelectorAll('[data-place]').forEach(r=>r.onclick=()=>{ const x=mk[r.dataset.place]; if(x){ m.setView(x.getLatLng(),14); x.openPopup(); } });
}
function vSettings(){
  $('#view').innerHTML = head('Settings','Connect this console to your Fleetbase API.') + `
  <div class="card" style="max-width:720px"><div class="fields">
    <label class="f full">API host<input id="sHost" value="${esc(cfg.host)}" placeholder="http://localhost:8000"></label>
    <label class="f full">API secret key<input id="sKey" type="password" value="${esc(cfg.key)}" placeholder="flb_live_…"></label>
    <label class="f full" style="display:flex;gap:8px;align-items:center;font-weight:600"><input type="checkbox" id="sDemo" ${cfg.demo?'checked':''} style="width:auto"> Use demo data instead of the API</label>
  </div><div class="row"><button class="btn dark" data-act="save-settings">Save &amp; connect</button><button class="btn" data-act="test">Test connection</button></div>
  <p class="muted" style="font-size:12.5px;margin-top:14px">Create a key in Fleetbase under <i>Developers → API Keys</i>. The key is kept in this browser's local storage only and sent as a Bearer token to your API host. The default host comes from <span class="mono">fleetbase.config.json</span>.</p></div>`;
}

/* ---------------- order modal / actions ---------------- */
function openModal(html){ $('#sheet').innerHTML=html; $('#modal').hidden=false; }
function closeModal(){ $('#modal').hidden=true; maps=maps.filter(m=>{ if(m._container.closest('#sheet')){ m.remove(); return false; } return true; }); }
function orderDetail(id){
  const o=DB.orders.find(x=>x.id===id); if(!o) return;
  const flow=['created','dispatched','enroute','completed'], idx=flow.indexOf(o.status);
  const freeDrivers=DB.drivers.filter(d=>d.online);
  openModal(`<div class="row" style="justify-content:space-between"><div><h2 class="mono">${esc(o.ref)}</h2><span class="muted">${esc(o.customer||'')} · created ${ago(o.created)} · ${o.items} item(s)</span></div>${pill(o.status)}</div>
    <div class="map" id="omap" style="height:240px;margin:16px 0"></div>
    <div class="split" style="grid-template-columns:1fr 1fr">
      <div><div class="steps">${flow.map((s,i)=>`<div class="s ${o.status==='canceled'?'':i<idx?'done':i===idx?'now':''}"><i></i><div><b style="text-transform:capitalize">${s==='enroute'?'en route':s}</b>${i===0?`<div class="muted" style="font-size:12.5px">${placeLabel(o.pickup)}</div>`:''}${i===3?`<div class="muted" style="font-size:12.5px">${placeLabel(o.dropoff)}</div>`:''}</div></div>`).join('')}</div></div>
      <div><label class="f">Assigned driver<select id="odrv" ${['completed','canceled'].includes(o.status)?'disabled':''}><option value="">— unassigned —</option>${freeDrivers.concat(DB.drivers.filter(d=>d.id===o.driver&&!d.online)).map(d=>`<option value="${esc(d.id)}" ${d.id===o.driver?'selected':''}>${esc(d.name)}</option>`).join('')}</select></label>
      ${o.eta?`<p class="muted">ETA in <b class="mono">${inMin(o.eta)}</b></p>`:''}</div>
    </div>
    <div class="row" style="justify-content:space-between;margin-top:10px"><button class="btn" data-act="close">Close</button><div class="row">
      ${!['completed','canceled'].includes(o.status)?`<button class="btn" data-act="cancel" data-id="${esc(o.id)}">Cancel order</button>`:''}
      ${o.status==='created'?`<button class="btn primary" data-act="dispatch" data-id="${esc(o.id)}">Assign &amp; dispatch</button>`:''}
      ${o.status==='dispatched'?`<button class="btn primary" data-act="start" data-id="${esc(o.id)}">Mark en route</button>`:''}
      ${o.status==='enroute'?`<button class="btn primary" data-act="complete" data-id="${esc(o.id)}">Mark delivered</button>`:''}
    </div></div>`);
  setTimeout(()=>{ if(!window.L) return; const el=$('#omap'); const m=L.map(el,{zoomControl:false}); maps.push(m);
    L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/{z}/{x}/{y}{r}.png',{attribution:'&copy; OpenStreetMap &copy; CARTO'}).addTo(m);
    const a=ll(o.pickup), b=ll(o.dropoff); if(a) L.marker(a,{icon:pinIcon('#1b2240')}).addTo(m).bindTooltip('Pickup'); if(b) L.marker(b,{icon:pinIcon('#ff5a1f')}).addTo(m).bindTooltip('Drop-off');
    if(a&&b){ L.polyline([a,b],{color:'#ff5a1f',weight:3}).addTo(m); m.fitBounds([a,b],{padding:[30,30]}); } else m.setView(a||b||[24.86,67.0],12); },30);
}
async function transition(id, action){
  const o=DB.orders.find(x=>x.id===id); const drv=$('#odrv')?.value || o.driver;
  if(action==='dispatch' && !drv) return toast('Pick a driver first');
  try{
    if(!cfg.demo){
      if(action==='dispatch'){ if(drv!==o.driver) await api('orders/'+id,{method:'PUT',body:{driver:drv}}); await api('orders/'+id+'/dispatch',{method:'POST'}); }
      else if(action==='cancel') await api('orders/'+id+'/cancel',{method:'DELETE'});
      else await api('orders/'+id+'/'+action,{method:'POST'});
    }
    const next={dispatch:'dispatched',start:'enroute',complete:'completed',cancel:'canceled'}[action];
    Object.assign(o,{status:next, driver:action==='cancel'?o.driver:drv, eta: next==='completed'||next==='canceled'?null:(o.eta||new Date(Date.now()+35*60e3).toISOString()), onTime: next==='completed' ? (o.eta? new Date(o.eta)>=Date.now() : true) : o.onTime});
    if(next==='dispatched'||next==='enroute') o.created=o.created;
    toast(`${o.ref} → ${next}`); orderDetail(id); route();
  }catch(e){ toast('API: '+e.message); }
}
function newOrder(){
  const opts=DB.places.map(p=>`<option value="${esc(p.id)}">${esc(p.name)}</option>`).join('');
  openModal(`<h2>New order</h2><p class="muted">Pick a saved place or enter coordinates.</p>
  <div class="fields">
    <label class="f">Pickup place<select id="nPu"><option value="">— custom —</option>${opts}</select></label>
    <label class="f">Customer / recipient<input id="nCust" placeholder="e.g. Imtiaz Supermarket"></label>
    <label class="f full">Drop-off address<input id="nDo" placeholder="Street, area, city"></label>
    <label class="f">Drop-off latitude<input id="nLat" type="number" step="any" value="24.8935"></label>
    <label class="f">Drop-off longitude<input id="nLng" type="number" step="any" value="67.0281"></label>
    <label class="f full">Notes<input id="nNotes" placeholder="Gate code, handling instructions…"></label>
  </div>
  <div class="row" style="justify-content:flex-end"><button class="btn" data-act="close">Cancel</button><button class="btn primary" data-act="create">Create order</button></div>`);
}
async function createOrder(){
  const pu=DB.places.find(p=>p.id===$('#nPu').value), lat=+$('#nLat').value, lng=+$('#nLng').value, addr=$('#nDo').value.trim(), cust=$('#nCust').value.trim();
  if(!addr) return toast('Drop-off address is required');
  if(!isFinite(lat)||!isFinite(lng)||Math.abs(lat)>90||Math.abs(lng)>180) return toast('Check the drop-off coordinates');
  const pickup = pu ? {name:pu.name, street1:pu.street, latitude:pu.pos?.[0], longitude:pu.pos?.[1]} : {name:'Pickup', street1:'—', latitude:24.8607, longitude:67.0011};
  const dropoff = {name:cust||addr, street1:addr, latitude:lat, longitude:lng};
  try{
    let o;
    if(cfg.demo) o={id:'order_'+Date.now(), ref:'FLB'+Math.floor(900000+Math.random()*99999), status:'created', pickup, dropoff, driver:null, created:new Date().toISOString(), eta:null, notes:$('#nNotes').value, items:1, customer:cust};
    else o=normOrder(await api('orders',{method:'POST',body:{pickup,dropoff,notes:$('#nNotes').value}}));
    DB.orders.unshift(o); closeModal(); toast('Order '+o.ref+' created'); orderDetail(o.id); route();
  }catch(e){ toast('API: '+e.message); }
}

/* ---------------- routing & events ---------------- */
const VIEWS={dashboard:vDashboard,orders:vOrders,fleet:vFleet,places:vPlaces,settings:vSettings};
function route(){
  const r=(location.hash.replace('#/','')||'dashboard'); const v=VIEWS[r]?r:'dashboard';
  document.querySelectorAll('#tabs a').forEach(a=>a.classList.toggle('on',a.dataset.r===v));
  const c=$('#conn'); c.className='conn'+(cfg.demo?'':' live'); c.innerHTML=`<i></i>${cfg.demo?'Demo data':'Live · '+esc(cfg.host.replace(/^https?:\/\//,''))}`;
  VIEWS[v]();
}
document.addEventListener('click', async e=>{
  const t=e.target.closest('[data-act],[data-order],[data-of]'); if(!t) return;
  if(t.dataset.order) return orderDetail(t.dataset.order);
  if(t.dataset.of){ oFilter=t.dataset.of; return vOrders(); }
  const a=t.dataset.act;
  if(a==='close') return closeModal();
  if(a==='new-order') return newOrder();
  if(a==='create') return createOrder();
  if(['dispatch','start','complete','cancel'].includes(a)) return transition(t.dataset.id,a);
  if(a==='save-settings'||a==='test'){
    const host=$('#sHost').value.trim(), key=$('#sKey').value.trim(), demo=$('#sDemo').checked;
    if(a==='test'){ const prev={...cfg}; Object.assign(cfg,{host,key}); try{ await api('orders?limit=1'); toast('Connected ✓'); }catch(err){ toast('Connection failed: '+err.message); } Object.assign(cfg,prev); return; }
    Object.assign(cfg,{host,key,demo}); store.set('host',host); store.set('key',key); store.set('demo',demo);
    DB={orders:[],drivers:[],vehicles:[],places:[]}; await refresh(); toast(demo?'Using demo data':'Loaded live data'); location.hash='#/dashboard'; route();
  }
});
$('#modal').addEventListener('click',e=>{ if(e.target.id==='modal') closeModal(); });
document.addEventListener('keydown',e=>{ if(e.key==='Escape') closeModal(); });
window.addEventListener('hashchange',route);
(async()=>{ await loadConfig(); try{ await refresh(); }catch(e){ toast(e.message); } route();
  setInterval(async()=>{ if(!cfg.demo && $('#modal').hidden){ await refresh(); route(); } }, 30000); })();
})();
