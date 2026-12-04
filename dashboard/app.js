(() => {
  "use strict";
  let data = JSON.parse(document.getElementById("dashboard-data").textContent);
  const live = document.documentElement.dataset.mode === "live";
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char]));
  const labels = {baseline:"基线",planned:"计划中",running:"运行中",observed:"筛选观测",confirmed:"已确认",inconclusive:"证据不足",not_promoted:"未晋级",failed:"失败",cancelled:"已取消",completed:"已完成",skipped:"跳过",proposed:"提议",implemented:"已实施",validated:"已验证",reverted:"已撤回"};
  const categories = {confirmed:"项目实测经验",methodologies:"外部方法论",failures:"失败与边界",hypotheses:"待验证假设",research:"项目调研"};
  const headings = {hardware:["硬件报告","先看规格，再看满载实测。","按设备、精度、方向和聚合口径对标；满载证据不齐全时禁止标为已打满。"],iterations:["迭代优化","每一轮，都有据可循。","追踪优化过程、审视真实结果，让实验转化为可复用的经验。"],knowledge:["经验沉淀","从一次发现，到下次起点。","保留适用条件、验证边界和原始来源，让经验能够被正确复用。"],changes:["框架演进","让优化器，也持续进化。","回看 RSI 流程的变化、依据与验证，区分文档实施和运行效果。"]};
  let state = {view:"iterations", project:"", search:"", status:"", category:"", series:"", metric:"throughput_tok_s"};
  try { Object.assign(state, JSON.parse(localStorage.getItem("bprsi-dashboard-v1") || "{}")); } catch (_) {}
  if (!headings[state.view]) state.view="iterations";
  const num = value => typeof value === "number" && Number.isFinite(value) ? value.toLocaleString("zh-CN",{maximumFractionDigits:2}) : "—";
  const date = value => value ? new Date(value).toLocaleString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false}) : "未记录时间";
  const pill = value => `<span class="pill ${esc(value)}">${esc(labels[value] || value || "未记录")}</span>`;
  const searchable = item => [item.id,item.title,item.summary,item.round,item.workload,item.source_status,item.rationale].filter(Boolean).join(" ").toLowerCase().includes(state.search.toLowerCase());
  const byProject = item => !state.project || !item.project || item.project === state.project;
  const rounds = () => data.iterations.filter(item => (!state.project || item.project === state.project) && searchable(item));
  const knowledge = () => data.knowledge.filter(item => byProject(item) && searchable(item));
  const changes = () => data.changes.filter(item => byProject(item) && searchable(item));
  const projectTitle = id => data.projects.find(p=>p.id===id)?.title || id || "跨项目";
  const seriesKey = row => `${row.project}::${row.workload}::${row.comparison_key || row.source.path}`;
  const persist = () => {try {localStorage.setItem("bprsi-dashboard-v1",JSON.stringify(state));} catch (_) {}};
  function options(element, items, selected) {
    element.innerHTML = items.map(([value,label])=>`<option value="${esc(value)}">${esc(label)}</option>`).join("");
    element.value = items.some(([value])=>value===selected) ? selected : (items[0]?.[0] || "");
    return element.value;
  }
  function render() {
    if (state.project && !data.projects.some(p=>p.id===state.project)) state.project="";
    options($("project-filter"),[["","全部项目"],...data.projects.map(p=>[p.id,p.title])],state.project);
    $("search").value=state.search;
    document.querySelectorAll(".nav").forEach(button=>{button.classList.toggle("active",button.dataset.view===state.view);button.setAttribute("aria-current",button.dataset.view===state.view?"page":"false");});
    const [crumb,title,description]=headings[state.view];
    $("crumb").textContent=crumb; $("page-title").textContent=title; $("page-description").textContent=description;
    document.querySelectorAll(".view").forEach(el=>el.hidden=el.id!==`view-${state.view}`);
    $("nav-rounds").textContent=data.iterations.length; $("nav-knowledge").textContent=data.knowledge.length; $("nav-changes").textContent=data.changes.length;
    const rows=rounds(), ks=knowledge(), cs=changes();
    $("stat-rounds").textContent=rows.length; $("stat-confirmed").textContent=rows.filter(r=>r.status==="confirmed").length;
    $("stat-knowledge").textContent=ks.length; $("stat-changes").textContent=cs.length;
    $("source-caption").textContent="来自仓库记录 · 不推断缺失结果";
    $("snapshot-time").textContent=`快照：${date(data.generated_at)} · 上海时间`;
    $("warnings").hidden=!data.warnings.length;
    $("warnings").textContent=data.warnings.length ? `数据提示（${data.warnings.length}）：${data.warnings.join("；")}` : "";
    options($("status-filter"),[["","全部状态"],...Object.entries(labels).filter(([key])=>data.iterations.some(r=>r.status===key))],state.status);
    renderHardware(); renderChart(rows); renderRounds(rows); renderKnowledge(ks); renderChanges(cs); persist();
  }
  function renderHardware() {
    const reports=(data.hardware||[]).filter(r=>(!state.project||r.project===state.project)&&searchable(r));
    $("nav-hardware").textContent=(data.hardware||[]).length;
    $("hardware-reports").innerHTML='<p class="note">打满指目标资源充分施压并达到稳定平台，不等于达到理论峰值。完整性检查不替代原始证据审阅或硬件验收。官标达成率不设通用通过线。</p>'+reports.map(r=>`<article class="panel"><div class="panel-heading"><div><h2>${esc(r.title)}</h2><p>${esc(r.node)} · ${esc(r.model||"型号待确认")} · ${date(r.recorded_at)}</p></div></div><div class="hardware-body"><h3>一、硬件规格分析</h3><p>${esc(r.analysis||"尚未填写规格与瓶颈分析")}</p><div class="table-scroll"><table><thead><tr><th>规格</th><th>实际识别 / 交付</th><th>官标及来源</th><th>差异分析</th></tr></thead><tbody>${r.specifications.map(x=>`<tr><td>${esc(x.name)}</td><td>${esc(x.observed??"未识别")}</td><td>${esc(x.official??"未确认")} ${officialLink(x.source)}</td><td>${esc(x.analysis||"待分析")}</td></tr>`).join("")}</tbody></table></div><h3>二、算力、带宽与通信实测对标</h3><div class="table-scroll"><table><thead><tr><th>测试 / 范围</th><th>实测</th><th>官标</th><th>达成率</th><th>满载证据</th></tr></thead><tbody>${r.measurements.map(x=>`<tr><td>${esc(x.name)}<small class="cell-sub">${esc(x.measured_basis||"实测口径待补")}</small></td><td>${num(x.measured)} ${esc(x.unit)}</td><td>${num(x.official)} ${esc(x.unit)} ${officialLink(x.official_source)}<small class="cell-sub">${esc(x.official_basis||"官标口径待确认")}</small></td><td>${x.attainment_pct==null?"不可比 / 待补":num(x.attainment_pct)+"%"}</td><td>${x.saturation_complete?"满载材料齐全 · 待审阅":esc(x.saturation_gaps.join("；"))}<details><summary>测试与证据</summary><p>${esc(x.command||"未记录命令")}<br>${esc(x.tool_version||"")}</p><pre>${esc(JSON.stringify(x.load,null,2))}</pre>${sourceButtons(x.evidence_links||[])}</details></td></tr>`).join("")}</tbody></table></div>${sourceButtons([r.source])}</div></article>`).join("")+(reports.length?'':'<div class="empty">暂无结构化硬件实测报告。模板位于 dashboard/templates/hardware.json；未测值保持空白。</div>')+'<article class="panel"><div class="panel-heading"><h2>已有验收报告原文</h2></div><div class="hardware-body">'+sourceButtons((data.hardware_documents||[]).filter(x=>!state.project||x.path.startsWith(state.project+"/")))+'</div></article>';
  }
  function officialLink(url) {
    try {const u=new URL(url);return ["https:","http:"].includes(u.protocol)?`<a href="${esc(u.href)}" target="_blank" rel="noopener noreferrer">来源 ↗</a>`:"";} catch(_){return "";}
  }
  function renderChart(rows) {
    const groups=new Map();
    rows.forEach(row=>{const key=seriesKey(row);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(row);});
    groups.forEach(list=>{if(list.every(row=>row.source_kind==="record"))list.sort((a,b)=>a.round-b.round||Date.parse(a.recorded_at)-Date.parse(b.recorded_at));});
    state.series=options($("series-filter"),[...groups].map(([key,list])=>[key,`${projectTitle(list[0].project)} · ${list[0].workload}${list[0].comparison_key?" · "+list[0].comparison_key:" · 历史观测"}`]),state.series);
    const series=groups.get(state.series)||[];
    const available=Object.entries(data.metrics).filter(([key])=>series.some(row=>typeof row.metrics?.[key]==="number"));
    state.metric=options($("metric-filter"),available.map(([key,meta])=>[key,`${meta.label} · ${meta.unit}`]),state.metric);
    if (!available.length) {$("chart").innerHTML='<div class="empty">尚无可绘制的实测指标。缺失数据保留为空。</div>';return;}
    const values=series.map(row=>row.metrics?.[state.metric]).filter(value=>typeof value==="number");
    let low=Math.min(...values),high=Math.max(...values),pad=(high-low)*.25 || Math.abs(high)*.1 || 1;
    low=Math.max(0,low-pad);high+=pad;
    const W=1000,H=230,L=68,R=25,T=26,B=36,w=W-L-R,h=H-T-B;
    const x=index=>L+(series.length>1?index*w/(series.length-1):w/2), y=value=>T+h-(value-low)/(high-low)*h;
    let svg=`<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(data.metrics[state.metric].label)}逐轮记录图">`;
    for(let i=0;i<4;i++) {const v=low+(high-low)*i/3,yy=y(v);svg+=`<line x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}" stroke="#eaf0e7" stroke-dasharray="3 5"/><text class="chart-label" x="${L-13}" y="${yy+3}" text-anchor="end">${esc(num(v))}</text>`;}
    let segment=[];const segments=[];
    series.forEach((row,i)=>{if(typeof row.metrics?.[state.metric]==="number")segment.push(`${x(i)},${y(row.metrics[state.metric])}`);else{if(segment.length)segments.push(segment);segment=[];}});if(segment.length)segments.push(segment);
    segments.forEach(points=>{svg+=`<polyline points="${points.join(" ")}" fill="none" stroke="#80af97" stroke-width="2"/>`;});
    series.forEach((row,i)=>{
      const value=row.metrics?.[state.metric],xx=x(i);
      if(i===0||i===series.length-1||i%Math.max(1,Math.ceil(series.length/8))===0) svg+=`<text class="chart-label" x="${xx}" y="${H-10}" text-anchor="middle">${esc(String(row.round).startsWith("Baseline")?"基线":`R${row.round}`)}</text>`;
      if(typeof value!=="number") return;
      const color=row.status==="confirmed"?"#15816b":row.status==="baseline"?"#657b73":row.status==="not_promoted"?"#c38a46":"#92b8a4";
      svg+=`<circle class="chart-point" tabindex="0" role="button" data-round="${esc(row.uid)}" cx="${xx}" cy="${y(value)}" r="${row.status==="confirmed"?5.5:4.5}" fill="${color}" aria-label="轮次 ${esc(row.round)} ${esc(row.title)} ${esc(num(value))}"><title>${esc(row.title)} · ${esc(num(value))} ${esc(data.metrics[state.metric].unit)} · ${esc(row.source_status)}</title></circle>`;
      if(i===0||i===series.length-1)svg+=`<text class="chart-value" x="${xx}" y="${y(value)-14}" text-anchor="${i===0?"start":"end"}">${esc(num(value))}</text>`;
    });
    svg+='</svg>';$("chart").innerHTML=svg;
    $("chart-note").textContent=series.some(r=>!r.comparison_key)?"按记录顺序展示；历史配置/并发可能变化，不自动计算配对收益。":"仅展示同 comparison_key 的记录；门禁结论以来源为准。";
  }
  function renderRounds(rows) {
    const visible=rows.filter(row=>!state.status||row.status===state.status);
    $("round-count").textContent=`${visible.length} RECORDS`; $("round-empty").hidden=visible.length>0;
    $("rounds-body").innerHTML=visible.map(row=>`<tr><td><span class="round-code">${esc(String(row.round).startsWith("Baseline")?"BASELINE":"R"+row.round)}</span><span class="cell-sub">${esc(row.workload)}</span></td><td><span class="change-title">${esc(row.title)}</span><span class="explanation">${esc(row.summary||row.hypothesis||"尚未记录优化意图")}</span></td><td><span class="metric-value">${num(row.metrics?.throughput_tok_s)}</span></td><td>${pill(row.status)}<span class="cell-sub">${esc(row.source_status||"")}</span></td><td><span class="link-count">${row.knowledge_refs?.length||0} 经验 · ${row.change_refs?.length||0} 变更</span></td><td><button class="text-button" data-round="${esc(row.uid)}">审阅 ↗</button></td></tr>`).join("");
  }
  function renderKnowledge(items) {
    options($("knowledge-filter"),[["","全部经验类别"],...Object.entries(categories)],state.category);
    const filtered=items.filter(item=>!state.category||item.category===state.category);
    $("knowledge-grid").innerHTML=filtered.map(item=>{
      const count=data.iterations.filter(r=>r.knowledge_refs?.includes(item.id)).length;
      return `<article class="knowledge-card"><div><span class="pill ${item.category==="confirmed"?"confirmed":"proposed"}">${esc(categories[item.category]||item.category)}</span></div><h3>${esc(item.title)}</h3><p>${esc(item.summary)}</p><footer><span>${count} 个显式关联轮次 · ${item.project?"项目内":"跨项目"}</span><button class="text-button" data-knowledge="${esc(item.id)}">查看来源 ↗</button></footer></article>`;
    }).join("") || '<div class="empty">尚无匹配的经验记录。</div>';
  }
  function renderChanges(items) {
    $("changes-list").innerHTML=items.map(item=>`<article class="evolution-item"><div class="evolution-meta"><span>${esc(date(item.recorded_at))}</span>${pill(item.status)}</div><h3>${esc(item.title)}</h3><p>${esc(item.summary||item.rationale||"未记录说明")}</p><button class="text-button" data-change="${esc(item.id)}">查看变更与验证 ↗</button></article>`).join("")||'<div class="empty">尚无显式框架变更记录。Git 提交不自动成为已验证的改进。</div>';
    $("commit-list").innerHTML=data.commits.map(item=>`<div class="compact-item"><code>${esc(item.commit)}</code><span>${esc(item.title)}<small>${esc(date(item.recorded_at))}</small></span></div>`).join("")||'<div class="empty">Git 历史不可用。</div>';
    $("working-list").innerHTML=data.working_tree.map(item=>`<div class="compact-item"><code>${esc(item.status)}</code><span>${esc(item.path)}<small>尚未提交 · 不代表已验证</small></span></div>`).join("")||'<div class="empty">没有检测到框架路径的未提交变动，或 Git 不可用。</div>';
  }
  function sourceButtons(links) {return (links||[]).map(link=>`<button class="source-button" data-document="${esc(link.path)}" ${link.available?"":"disabled"}>${link.available?"↗":"不可用 ·"} ${esc(link.path)}</button>`).join("");}
  function section(title,body) {return `<section class="detail-section"><h3>${esc(title)}</h3>${body}</section>`;}
  function dialog(kicker,title,body) {$("detail-kicker").textContent=kicker;$("detail-title").textContent=title;$("detail-body").innerHTML=body;if(!$("detail-dialog").open)$("detail-dialog").showModal();}
  function duration(stage) {
    if (!stage.started_at) return "耗时未记录";
    if (!stage.finished_at && stage.status!=="running") return "结束时间未记录";
    const seconds=((stage.finished_at?Date.parse(stage.finished_at):Date.now())-Date.parse(stage.started_at))/1000;
    return `${stage.finished_at?"":"已运行 "}${num(Math.max(0,seconds))} s`;
  }
  function openRound(uid) {
    const row=data.iterations.find(item=>item.uid===uid);if(!row)return;
    const baseline=data.iterations.find(item=>item.project===row.project&&item.id===row.baseline_id);
    const comparable=baseline&&baseline.status==="baseline"&&row.comparison_key&&baseline.comparison_key===row.comparison_key&&baseline.workload===row.workload;
    const metrics=Object.entries(data.metrics).map(([key,meta])=>{
      let difference="";const value=row.metrics?.[key],base=baseline?.metrics?.[key];
      if(comparable&&typeof value==="number"&&typeof base==="number"&&base>0) difference=`<small>相对基准观测差异 ${num((value/base-1)*100)}% · ${meta.direction==="higher"?"越高越好":"越低越好"}</small>`;
      return `<div><small>${esc(meta.label)} · ${esc(meta.unit)}</small><strong>${num(value)}</strong>${difference}</div>`;
    }).join("");
    const relatedK=(row.knowledge_refs||[]).map(ref=>{const k=data.knowledge.find(k=>k.id===ref);return k?`<button class="source-button" data-knowledge="${esc(ref)}">◇ ${esc(k.title)}</button>`:`<p class="missing">经验引用不可用：${esc(ref)}</p>`;}).join("");
    const relatedC=(row.change_refs||[]).map(ref=>{const c=data.changes.find(c=>c.id===ref);return c?`<button class="source-button" data-change="${esc(ref)}">⌘ ${esc(c.title)}</button>`:`<p class="missing">变更引用不可用：${esc(ref)}</p>`;}).join("");
    dialog(`ROUND ${row.round} · ${row.workload}`,row.title,
      `${pill(row.status)}<span class="muted"> · ${esc(projectTitle(row.project))} · ${esc(date(row.recorded_at))}</span>`+
      section("本轮改了什么 / 优化假设",`<p>${esc(row.summary||row.hypothesis||"未记录")}</p>`)+
      `<div class="detail-metrics">${metrics}</div>`+
      section("判定与验证边界",`<p>${esc(row.decision||row.source_status||"未记录判定")}</p><p class="note">${esc(row.limitations||(!comparable?"未具备可比协议与基准引用；不自动计算收益。":"数值差异不代替质量、SLA 与稳定性门禁。"))}</p>`)+
      section("执行阶段",row.stages?.length?`<div class="stages">${row.stages.map(stage=>`<div class="stage">${esc(stage.name)} ${pill(stage.status)}<small>${esc(duration(stage))}</small></div>`).join("")}</div>`:'<p class="missing">未记录阶段事件；不从文件时间推断执行进度或耗时。</p>')+
      section("经验与框架变更",(relatedK+relatedC||'<p class="missing">尚无显式关联。</p>')+(row.association_note?`<p class="note">${esc(row.association_note)}</p>`:""))+
      section("来源与证据",sourceButtons([row.source,...(row.evidence_links||[])])+`<p class="muted">${row.source_line?`CSV 第 ${row.source_line} 行 · `:""}${esc(row.source_kind)}</p>`));
  }
  function openKnowledge(id) {
    const item=data.knowledge.find(k=>k.id===id);if(!item)return;
    const related=data.iterations.filter(row=>row.knowledge_refs?.includes(id));
    dialog(categories[item.category]||item.category,item.title,section("证据级别",`<p>${item.category==="confirmed"?"归档于 confirmed；仍以文中的适用条件和来源为准。":"外部方法或待验证资料，不能视为本项目已确认收益。"}</p>`)+section("关联轮次",related.map(row=>`<button class="source-button" data-round="${esc(row.uid)}">R${esc(row.round)} · ${esc(row.title)}</button>`).join("")||'<p class="missing">暂无显式关联轮次。</p>')+section("文档",sourceButtons([item.source]))+documentPreview(item.source.path));
  }
  function openChange(id) {
    const item=data.changes.find(c=>c.id===id);if(!item)return;
    const related=data.iterations.filter(row=>row.change_refs?.includes(id));
    dialog("FRAMEWORK EVOLUTION",item.title,pill(item.status)+section("变更与原因",`<p>${esc(item.summary||"未记录")}</p><p>${esc(item.rationale||"")}</p>`)+section("验证与影响范围",`<p>${esc(item.validation||"尚未记录验证")}</p><p class="note">文档实施、代码实现和目标机效果是不同状态。Git 是否提交请查看框架演进页面。</p>`)+section("关联轮次",related.map(row=>`<button class="source-button" data-round="${esc(row.uid)}">R${esc(row.round)} · ${esc(row.title)}</button>`).join("")||'<p class="missing">尚无显式关联轮次。</p>')+section("文件与证据",sourceButtons([...(item.file_links||[]),...(item.evidence_links||[]),item.source])));
  }
  function documentPreview(path) {
    const doc=data.documents[path];if(!doc)return '<p class="missing">该来源在当前快照中不可用。</p>';
    return `<p class="muted">SHA256 ${esc(doc.sha256)}${doc.truncated?" · 仅显示前 120 KB":""}</p><pre class="document-content">${esc(doc.text)}</pre>`;
  }
  document.addEventListener("click",event=>{
    const node=event.target.closest("[data-round],[data-knowledge],[data-change],[data-document],[data-view]");if(!node)return;
    if(node.dataset.view){state.view=node.dataset.view;render();}
    else if(node.dataset.round)openRound(node.dataset.round);
    else if(node.dataset.knowledge)openKnowledge(node.dataset.knowledge);
    else if(node.dataset.change)openChange(node.dataset.change);
    else if(node.dataset.document)dialog("SOURCE / 原始记录",node.dataset.document,documentPreview(node.dataset.document));
  });
  document.addEventListener("keydown",event=>{if(event.key==="Enter"&&event.target.matches(".chart-point"))openRound(event.target.dataset.round);});
  $("close-dialog").onclick=()=>$("detail-dialog").close();
  $("detail-dialog").addEventListener("click",event=>{if(event.target===$("detail-dialog")){const rect=event.target.getBoundingClientRect();if(event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom)event.target.close();}});
  [["project-filter","project"],["status-filter","status"],["knowledge-filter","category"],["series-filter","series"],["metric-filter","metric"]].forEach(([id,key])=>$(id).addEventListener("change",()=>{state[key]=$(id).value;render();}));
  $("search").addEventListener("input",()=>{state.search=$("search").value;render();$("search").focus();});
  $("export-review").onclick=()=>{
    const rows=rounds().filter(row=>!state.status||row.status===state.status);
    let text=`# BestPracticesRSI 视图摘要\n\n快照：${data.generated_at}\n项目：${projectTitle(state.project)}\n筛选：${state.search||"无"}\n\n`;
    if(state.view==="iterations")rows.forEach(row=>{text+=`## R${row.round} · ${row.title}\n\n场景：${row.workload}\n判定：${row.source_status}\n${row.summary||""}\n来源：${row.source.path}${row.source_line?":"+row.source_line:""}\n指标：${JSON.stringify(row.metrics)}\n\n`;});
    if(state.view==="knowledge")knowledge().filter(k=>!state.category||k.category===state.category).forEach(k=>{text+=`## ${k.title}\n\n类别：${categories[k.category]||k.category}\n来源：${k.source.path}\n${k.summary}\n\n`;});
    if(state.view==="hardware")text+="## 硬件报告\n\n"+JSON.stringify((data.hardware||[]).filter(r=>(!state.project||r.project===state.project)&&searchable(r)),null,2)+"\n";
    if(state.view==="changes")changes().forEach(c=>{text+=`## ${c.title}\n\n状态：${labels[c.status]}\n${c.summary}\n验证：${c.validation||"未记录"}\n来源：${c.source.path}\n\n`;});
    const url=URL.createObjectURL(new Blob([text],{type:"text/markdown;charset=utf-8"}));const a=document.createElement("a");a.href=url;a.download="rsi-review.md";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  function connection(ok,message) {$("live-text").textContent=message;$("live-text").parentElement.classList.toggle("error",!ok);}
  async function refresh() {
    try {const response=await fetch("/api/snapshot",{cache:"no-store"});if(!response.ok)throw Error(response.status);const next=await response.json();
      // A half-written record does not erase the previous coherent view.
      if(next.warnings.length>data.warnings.length){connection(false,`记录不完整 · 保留上次视图（${next.warnings.length} 条提示）`);return;}
      if(next.version!==data.version){data=next;render();}connection(true,`实时 · ${new Date().toLocaleTimeString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false})} 已同步`);
    }catch(_){connection(false,"连接中断 · 保留上次视图，正在重试");}
  }
  render();connection(true,live?"实时只读 · 每 3 秒检查":"离线快照 · 重新导出后更新");
  if(live)setInterval(refresh,3000);
})();
