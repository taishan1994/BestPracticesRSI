(() => {
  "use strict";
  let data = JSON.parse(document.getElementById("dashboard-data").textContent);
  const live = document.documentElement.dataset.mode === "live";
  const $ = id => document.getElementById(id);
  const esc = value => String(value ?? "").replace(/[&<>"']/g, char => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[char]));
  const labels = {baseline:"基线",planned:"计划中",running:"运行中",observed:"筛选观测",confirmed:"已确认",inconclusive:"证据不足",not_promoted:"未晋级",failed:"失败",cancelled:"已取消",completed:"已完成",skipped:"跳过",proposed:"提议",implemented:"已实施",validated:"已验证",reverted:"已撤回"};
  const categories = {confirmed:"项目实测经验",methodologies:"外部方法论",failures:"失败与边界",hypotheses:"待验证假设",research:"项目调研"};
  const headings = {
    iterations: ["迭代优化", "按项目查看性能变化，点击测点查看该轮操作与证据。"],
    benchmarks: ["测试基准", "在任务卡里填写基准编号和版本，例如 B2@1。"],
    knowledge: ["经验沉淀", "查看实测经验、失败边界和外部方法论。"],
    changes: ["框架演进", "按来源项目追踪流程、工具和验收规则的变更。"],
    hardware: ["硬件报告", "查看硬件规格、满载测试和官标对比。"],
  };
  const deepseekProject = "projects/pro6000se/deepseek-v4.1-flash";
  let state = {view:"iterations", project:"", search:"", status:"", category:"", chartGroup:"", chartMetric:"output_tok_s_per_gpu", evolutionOwner:"", evolutionFramework:"", scene:"", page:1, pageSize:10};
  try { Object.assign(state, JSON.parse(localStorage.getItem("bprsi-dashboard-v1") || "{}")); } catch (_) {}
  const linkedProject = new URLSearchParams(location.search).get("project");
  // Open the iteration overview even if a previous visit used another view or filter.
  Object.assign(state, {
    view: "iterations",
    project: data.projects.find(project => project.id === linkedProject)?.id
      ?? data.projects.find(project => project.id === deepseekProject)?.id ?? "",
    search: "",
    status: "",
    scene: "",
    chartGroup: "",
    page: 1,
  });
  const num = value => typeof value === "number" && Number.isFinite(value) ? value.toLocaleString("zh-CN",{maximumFractionDigits:2}) : "—";
  const metricNumber = (value, metric) => ["relative_speedup","latency_ms"].includes(metric)&&Number.isFinite(value)
    ? value.toLocaleString("zh-CN",{maximumFractionDigits:5}) : num(value);
  const date = value => value ? new Date(value).toLocaleString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false}) : "未记录时间";
  const pill = value => `<span class="pill ${esc(value)}">${esc(labels[value] || value || "未记录")}</span>`;
  const searchable = item => [item.id,item.title,item.summary,item.round,item.workload,item.source_status,item.rationale].filter(Boolean).join(" ").toLowerCase().includes(state.search.toLowerCase());
  const byProject = item => !state.project || !item.project || item.project === state.project;
  const rounds = () => data.iterations.filter(item => (!state.project || item.project === state.project) && searchable(item));
  const knowledge = () => data.knowledge.filter(item => byProject(item) && searchable(item));
  const changes = () => data.changes.filter(item => (!state.project||(!item.project&&!item.source_project)||item.project===state.project||item.source_project===state.project) && searchable(item));
  const projectTitle = id => data.projects.find(p=>p.id===id)?.title || id || "跨项目";
  const seriesKey = row => `${row.project}::${row.workload}::${row.comparison_key || row.source.path}`;
  const scenarioKey = row => `${row.project}::${row.scene_label || row.workload}`;
  const scenarioLabel = row => row.scene_label || (row.project===deepseekProject
    ? ({"8192/1":"Prefill 场景 · 8192→1","8192/1024":"Decode 场景 · 8192→1024"}[row.workload]||row.workload) : row.workload);
  const filteredRounds = rows => rows.filter(row=>(!state.status||row.status===state.status)&&(!state.scene||scenarioKey(row)===state.scene));
  const persist = () => {try {localStorage.setItem("bprsi-dashboard-v1",JSON.stringify(state));} catch (_) {}};
  function options(element, items, selected) {
    element.innerHTML = items.map(([value,label])=>`<option value="${esc(value)}">${esc(label)}</option>`).join("");
    element.value = items.some(([value])=>value===selected) ? selected : (items[0]?.[0] || "");
    return element.value;
  }
  function experimentName(operator) {
    return [operator?.cli,operator?.model].filter(Boolean).join(" + ");
  }
  function renderOperators() {
    const panel = $("operator-results");
    const start = $("operator-start");
    const op = data.projects.find(p=>p.id===state.project)?.trajectory?.operator;
    start.hidden = !op?.initial_candidate;
    start.innerHTML = "";
    if (!start.hidden) {
      const link = (id,label) => {
        const row=data.iterations.find(r=>r.project===state.project && r.id===id);
        return row ? `<button type="button" data-round="${esc(row.uid)}">${esc(label)}</button>` : esc(label);
      };
      const ref = op.reference;
      const comparison = ref ? `<strong>优化前 · PyTorch Eager（GPU ${esc(op.gpu)}）</strong>　${ref.ms.toFixed(3)} ms → ${link(op.result_id,op.candidate)} ${ref.final_ms.toFixed(3)} ms · <strong>约 ${ref.speedup.toFixed(3)}×</strong>
        <p>原题 reference.py 逐专家筛选，使用 FP32 矩阵乘法与累加。${esc(ref.date)} 补测，六档延迟取几何均值。保留版本使用历史成绩，未同场配对。</p>
        <details><summary>六档对照与源码</summary><div class="table-wrap"><table><thead><tr><th>T</th><th>PyTorch (ms)</th><th>${esc(op.candidate)} (ms)</th><th>加速比</th></tr></thead>
        <tbody>${ref.shapes.map(([n,a,b])=>`<tr><td>${esc(n)}</td><td>${a.toFixed(6)}</td><td>${b.toFixed(6)}</td><td>${(a/b).toFixed(3)}×</td></tr>`).join("")}</tbody></table></div>
        ${ref.files.map((path,i)=>`<button data-document="${esc(path)}" ${data.documents[path]?"":"disabled"}>${["原始实现","补测日志","计时脚本","保留版本日志"][i]}</button>`).join("　")}</details>` : "";
      start.innerHTML = comparison + `<p>Agent 首版 ${link(op.initial_id,op.initial_candidate)} · ${esc(op.initial_summary)} ${esc(op.initial_status)}
        从首次六档计时 ${link(op.baseline_record_id,op.baseline_candidate)} 到 ${link(op.result_id,op.candidate)} 加速 ${op.latency_speedup.toFixed(3)}×。</p>`;
    }
    const operators = data.projects.filter(p => p.trajectory?.operator);
    const counts = Map.groupBy(operators, p => p.trajectory.operator.name);
    operators.sort((a,b) => counts.get(b.trajectory.operator.name).length - counts.get(a.trajectory.operator.name).length);
    panel.hidden = !operators.length || Boolean(state.project && !operators.some(p => p.id === state.project));
    if (panel.hidden) return;
    panel.innerHTML = operators.map(project => {
      const {operator, tracks} = project.trajectory;
      const metric = tracks[0].metric;
      const row = data.iterations.find(r => r.project === project.id && r.id === operator.result_id);
      if (!row) return "";
      const meta = data.metrics[metric];
      return `<a href="?project=${encodeURIComponent(project.id)}" aria-current="${project.id===state.project?"page":"false"}">
        <span>${esc(operator.name)} <small>GPU ${esc(operator.gpu)}</small></span>
        <small>${esc(experimentName(operator))}</small>
        <strong>${metricNumber(row.metrics[metric],metric)} <small>${esc(meta.unit)} ${meta.direction==="higher"?"↑":"↓"}</small></strong>
        <small>保留 ${esc(operator.candidate)} · 目标 ${esc(operator.target)}</small>
        ${operator.reference ? `<small>优化前 PyTorch · ${operator.reference.score.toFixed(3)}%<br>相对原始实现约 ${operator.reference.speedup.toFixed(3)}×</small>` : ""}
      </a>`;
    }).join("");
  }
  function roundMetric(row) {
    const operator = data.projects.find(p => p.id === row.project)?.trajectory?.operator;
    const keys = operator ? ["roofline_geomean_percent","output_tok_s_per_gpu","latency_ms","achieved_tflops","relative_speedup","throughput_tok_s"] : ["throughput_tok_s"];
    const key = keys.find(k => Number.isFinite(row.metrics?.[k]));
    return key ? `${metricNumber(row.metrics[key],key)} <small>${esc(data.metrics[key].unit)}</small>` : "—";
  }
  function render() {
    if (state.project && !data.projects.some(p=>p.id===state.project)) state.project="";
    options($("project-filter"),[["","全部项目"],...data.projects.map(p=>[p.id,[p.title,experimentName(p.trajectory?.operator)].filter(Boolean).join(" · ")])],state.project);
    $("search").value=state.search;
    document.querySelectorAll(".nav").forEach(button=>{button.classList.toggle("active",button.dataset.view===state.view);button.setAttribute("aria-current",button.dataset.view===state.view?"page":"false");});
    const [title,description]=headings[state.view];
    $("page-title").textContent=title; $("page-description").textContent=description;
    document.querySelectorAll(".view").forEach(el=>el.hidden=el.id!==`view-${state.view}`);
    const benchmarkView = state.view === "benchmarks";
    document.querySelector(".filterbar").hidden = benchmarkView;
    document.querySelector(".stats").hidden = benchmarkView;
    $("export-review").hidden = benchmarkView;
    $("nav-benchmarks").textContent = Object.keys(data.benchmarks || {}).length;
    if (benchmarkView) renderBenchmarks();
    $("nav-rounds").textContent=data.iterations.length; $("nav-knowledge").textContent=data.knowledge.length; $("nav-changes").textContent=data.changes.length;
    const rows=rounds(), ks=knowledge(), cs=changes();
    $("stat-rounds").textContent=rows.length; $("stat-confirmed").textContent=rows.filter(r=>r.status==="confirmed").length;
    $("stat-knowledge").textContent=ks.length; $("stat-changes").textContent=cs.length;
    $("snapshot-time").textContent=`快照：${date(data.generated_at)} · 上海时间`;
    $("warnings").hidden=!data.warnings.length;
    $("warnings").textContent=data.warnings.length ? `数据提示（${data.warnings.length}）：${data.warnings.join("；")}` : "";
    options($("status-filter"),[["","全部状态"],...Object.entries(labels).filter(([key])=>data.iterations.some(r=>r.status===key))],state.status);
    renderHardware(); renderOperators(); renderChart(); renderRounds(rows); renderKnowledge(ks); renderChanges(cs); persist();
  }
  function renderHardware() {
    const reports=(data.hardware||[]).filter(r=>(!state.project||r.project===state.project)&&searchable(r));
    $("nav-hardware").textContent=(data.hardware||[]).length;
    $("hardware-reports").innerHTML='<p class="note">打满指目标资源充分施压并达到稳定平台，不等于达到理论峰值。完整性检查不替代原始证据审阅或硬件验收。官标达成率不设通用通过线。</p>'+reports.map(r=>`<article class="panel"><div class="panel-heading"><div><h2>${esc(r.title)}</h2><p>${esc(r.node)} · ${esc(r.model||"型号待确认")} · ${date(r.recorded_at)}</p></div></div><div class="hardware-body"><h3>一、硬件规格分析</h3><p>${esc(r.analysis||"尚未填写规格与瓶颈分析")}</p><div class="table-scroll"><table><thead><tr><th>规格</th><th>实际识别 / 交付</th><th>官标及来源</th><th>差异分析</th></tr></thead><tbody>${r.specifications.map(x=>`<tr><td>${esc(x.name)}</td><td>${esc(x.observed??"未识别")}</td><td>${esc(x.official??"未确认")} ${officialLink(x.source)}</td><td>${esc(x.analysis||"待分析")}</td></tr>`).join("")}</tbody></table></div><h3>二、算力、带宽与通信实测对标</h3><div class="table-scroll"><table><thead><tr><th>测试 / 范围</th><th>实测</th><th>官标</th><th>达成率</th><th>满载证据</th></tr></thead><tbody>${r.measurements.map(x=>`<tr><td>${esc(x.name)}<small class="cell-sub">${esc(x.measured_basis||"实测口径待补")}</small></td><td>${num(x.measured)} ${esc(x.unit)}</td><td>${num(x.official)} ${esc(x.unit)} ${officialLink(x.official_source)}<small class="cell-sub">${esc(x.official_basis||"官标口径待确认")}</small></td><td>${x.attainment_pct==null?"不可比 / 待补":num(x.attainment_pct)+"%"}</td><td>${x.saturation_complete?"满载材料齐全 · 待审阅":esc(x.saturation_gaps.join("；"))}<details><summary>测试与证据</summary><p>${esc(x.command||"未记录命令")}<br>${esc(x.tool_version||"")}</p><pre>${esc(JSON.stringify(x.load,null,2))}</pre>${sourceButtons(x.evidence_links||[])}</details></td></tr>`).join("")}</tbody></table></div>${sourceButtons([r.source])}</div></article>`).join("")+(reports.length?'':'<div class="empty">暂无结构化硬件实测报告。模板位于 dashboard/templates/hardware.json；未测值保持空白。</div>')+'<article class="panel"><div class="panel-heading"><h2>已有验收报告原文</h2></div><div class="hardware-body">'+sourceButtons((data.hardware_documents||[]).filter(x=>!state.project||x.path.startsWith(state.project+"/")))+'</div></article>';
  }
  function officialLink(url) {
    try {const u=new URL(url);return ["https:","http:"].includes(u.protocol)?`<a href="${esc(u.href)}" target="_blank" rel="noopener noreferrer">来源 ↗</a>`:"";} catch(_){return "";}
  }
  function chartSeries() {
    const rows=data.iterations.filter(row=>!state.project||row.project===state.project);
    const configured=data.projects.find(p=>p.id===state.project&&p.chart_groups);
    $("chart-group-controls").hidden=!configured;
    $("chart-track-filter").hidden=true;
    if(configured){
      const config=configured.chart_groups, byId=new Map(rows.map(r=>[r.id,r]));
      const choices=config.groups.map(g=>[g.id,`${g.title}（${g.points.length}条）`]);
      state.chartGroup=options($("chart-group-filter"),choices,state.chartGroup||config.default_group);
      const group=config.groups.find(g=>g.id===state.chartGroup);
      const series=group.points.map((p,index)=>({...byId.get(p.id),chartLabel:p.label,chartStep:`R${index+1}`}));
      const metrics=Object.entries(data.metrics).filter(([key])=>series.some(r=>Number.isFinite(r.metrics?.[key])));
      state.chartMetric=options($("chart-metric-filter"),metrics.map(([key,v])=>[key,`${v.label} · ${v.unit}`]),state.chartMetric);
      const ungrouped=rows.filter(r=>!config.groups.some(g=>g.points.some(p=>p.id===r.id))).length;
      return metrics.length?{description:group.title,note:`${group.note} 横轴 R1、R2… 是本组按记录顺序编号的迭代展示序号；原始轮次与并发保留在详情。绘图分组不改变比较协议或自动确认收益。${ungrouped?`另有${ungrouped}条未分组记录，请在下方轮次表查看。`:""}`,
        tracks:[{metric:state.chartMetric,series,description:`${group.title} · ${data.metrics[state.chartMetric].label} (${data.metrics[state.chartMetric].unit})`,stages:group.points.map((p,index)=>`R${index+1}`),showStages:true}]}:null;
    }
    const tracks=[];
    for (const project of data.projects.filter(p=>!state.project||p.id===state.project)) {
      const owned=rows.filter(row=>row.project===project.id);
      if (project.chart_groups) {
        const config=project.chart_groups, group=config.groups.find(g=>g.id===config.default_group);
        const byId=new Map(owned.map(r=>[r.id,r]));
        const series=group.points.map((p,index)=>({...byId.get(p.id),chartLabel:p.label,chartStep:`R${index+1}`}));
        const metric=series.some(r=>Number.isFinite(r.metrics?.output_tok_s_per_gpu))?"output_tok_s_per_gpu":"throughput_tok_s";
        tracks.push({metric,series,showStages:true,description:`${project.title} · ${group.title} · ${data.metrics[metric].unit}`,stages:group.points.map((p,index)=>`R${index+1}`)});
        continue;
      }
      if (project.trajectory) {
        const byId=new Map(owned.map(row=>[row.id,row]));
        let {stages, tracks:projectTracks} = project.trajectory;
        const operator = project.trajectory.operator;
        const measuredOnly = Boolean(operator?.measured_only);
        if (operator?.focus_ids) {
          if (state.project) {
            const filter=$("chart-track-filter");
            filter.hidden=measuredOnly && !projectTracks[0].points.some(p=>p && !operator.focus_ids.includes(p.id));
            const choices=measuredOnly ? [["all","全部实测"],["focus","保留主线"]] : [["all","完整轨迹"],["focus","原主线"]];
            chartTrack=options(filter,choices,chartTrack);
          }
          const focus=state.project && chartTrack==="focus";
          if (focus || measuredOnly) {
            const selected=projectTracks[0].points.map((p,i)=>p && (!focus || operator.focus_ids.includes(p.id))?i:-1).filter(i=>i>=0);
            stages=selected.map(i=>stages[i]);
            projectTracks=projectTracks.map(track=>({...track,points:selected.map(i=>track.points[i])}));
          }
        }
        const groups = Map.groupBy(projectTracks, track=>track.comparison_key || "");
        if (state.project && groups.size > 2) {
          const lastStage = group=>Math.max(...group.map(track=>track.points.findLastIndex(Boolean)));
          const sorted = [...groups].sort((a,b)=>lastStage(b[1])-lastStage(a[1]));
          const filter = $("chart-track-filter");
          filter.hidden = false;
          chartTrack = options(filter, sorted.map(([key,group])=>[key,group[0].group_label||group[0].description]), chartTrack);
          projectTracks = groups.get(chartTrack);
        }
        projectTracks.forEach(track=>{
          const series=track.points.map(point=>point ? {...byId.get(point.id),chartLabel:point.label,chartOperation:point.operation||""}:null);
          const ref=operator?.reference;
          const hasRef=track.metric==="roofline_geomean_percent" && Number.isFinite(ref?.score);
          if (hasRef) {
            series.unshift({referenceProject:project.id, status:"baseline", metrics:{[track.metric]:ref.score},
              chartLabel:"PyTorch Eager", chartStep:`优化前 · PyTorch Eager · ${ref.date} 补测`});
          }
          tracks.push({
            metric:track.metric, description:state.project?track.description:`${project.title} · ${track.description}`,
            stages:hasRef ? ["原始实现",...stages] : stages, showStages:true,
            fullHistory:Boolean(!measuredOnly && operator?.focus_ids && (!state.project || chartTrack!=="focus")), series,
          });
        });
        continue;
      }
      const groups=new Map();
      owned.forEach(row=>{const key=seriesKey(row);if(!groups.has(key))groups.set(key,[]);groups.get(key).push(row);});
      for (const series of groups.values()) {
        const metric="throughput_tok_s";
        if (!series.some(row=>Number.isFinite(row.metrics?.[metric]))) continue;
        if(series.every(row=>row.source_kind==="record"))series.sort((a,b)=>a.round-b.round||Date.parse(a.recorded_at)-Date.parse(b.recorded_at));
        const workload=series[0].workload;
        const historical=series[0].source_kind==="historical_csv"&&project.id==="projects/pro6000se/deepseek-v4.1-flash";
        const phase=historical?({"8192/1":"Prefill 场景 · ","8192/1024":"Decode 场景 · "}[workload]||""):"";
        tracks.push({metric,series,showStages:true,
          description:`${project.title} · ${phase}${workload} · ${data.metrics[metric].unit}`,
          stages:series.map(row=>String(row.round).startsWith("Baseline")?"基线":`R${row.round}`)});
      }
    }
    const selectedTrajectory=data.projects.find(project=>project.id===state.project)?.trajectory;
    return tracks.length?{description:selectedTrajectory?.description||"按项目展示轨迹；有配置分组的项目展示默认组，选中项目后可切换",note:selectedTrajectory?.note||"不同场景独立纵轴；历史筛选记录的配置/并发可能变化。Prefill/Decode 为负载场景标签，非拆分阶段计时或局部算子吞吐。",tracks}:null;
  }
  let chartScope = "", chartWidth = 0, chartZoom = false, chartTrack;
  function pinChartAxes() {
    const chart = $("chart");
    chart.querySelectorAll(".chart-axis").forEach(axis=>axis.setAttribute("transform", `translate(${chart.scrollLeft} 0)`));
  }
  function renderChart() {
    const chart = $("chart"), zoom = $("chart-zoom"), hint = $("chart-scroll-hint");
    chartWidth = chart.clientWidth;
    const trace=chartSeries();
    const trajectory=data.projects.find(p=>p.id===state.project)?.trajectory;
    $("chart-description").textContent= [trace?.description,experimentName(trajectory?.operator)].filter(Boolean).join(" · ");
    zoom.hidden = !trace;
    if (!trace) {
      chartScope = "";
      hint.hidden = true;
      chart.innerHTML='<div class="empty">当前筛选范围没有实测指标。</div>';
      $("chart-note").textContent="计划和未完成的记录仍可在下方查看。";
      return;
    }
    let {tracks,stages,note}=trace;
    if (!$("chart-track-filter").hidden && !trajectory?.operator) {
      const first = Math.min(...tracks.map(track=>track.series.findIndex(Boolean)));
      const end = Math.max(...tracks.map(track=>track.series.findLastIndex(Boolean)))+1;
      tracks = tracks.map(track=>({...track, stages:track.stages.slice(first,end), series:track.series.slice(first,end)}));
    }
    const scope = JSON.stringify([state.project, state.chartGroup, state.chartMetric, chartTrack]);
    const previousOffset = chart.scrollLeft;
    const previousOverflow = chart.scrollWidth - chart.clientWidth;
    const showLatest = scope !== chartScope ? Boolean(state.project && !tracks[0].series[0]?.referenceProject) : previousOverflow - previousOffset < 4;
    chartScope = scope;
    const longest = Math.max(...tracks.map(track=>track.series.length));
    const W = Math.max(360, Math.ceil(chartWidth * (chartZoom ? 1.4 : 1)), 145 + (longest-1) * (chartZoom ? 78 : tracks[0].fullHistory ? 15 : 32));
    const H = 335;
    const panels=tracks.map((track,index)=>renderTrack(track,track.stages||stages,track.showStages??(index===tracks.length-1),W,H));
    chart.innerHTML=`<svg width="${W}" height="${H*tracks.length}" viewBox="0 0 ${W} ${H*tracks.length}" role="group" aria-label="优化轨迹">${panels.map((panel,index)=>`<g class="chart-track" transform="translate(0 ${H*index})">${panel}</g>`).join("")}</svg>`;
    chart.querySelectorAll(".chart-track").forEach(track=>spaceChartLabels(track,H));
    hint.hidden = W <= chartWidth;
    chart.scrollLeft = showLatest ? chart.scrollWidth-chart.clientWidth : previousOffset;
    pinChartAxes();
    const ref=trajectory?.operator?.reference;
    $("chart-note").textContent=(ref ? `原始实现为 ${ref.date} 补测的 PyTorch Eager，虚线表示跨时间对照。 ` : "") + note;
  }
  function spaceChartLabels(track,height) {
    const occupied=Array.from(track.querySelectorAll(".chart-point"),point=>point.getBBox());
    const labels=Array.from(track.querySelectorAll("[data-label-priority]"))
      .sort((a,b)=>Number(b.dataset.labelPriority)-Number(a.dataset.labelPriority));
    for(const label of labels) {
      const box=label.getBBox();
      const endpoint=label.classList.contains("chart-value")&&Number(label.dataset.labelPriority)>1;
      const offsets=endpoint?[0,-16,32,-32,48]:[0];
      const next=offsets.map(offset=>({x:box.x,y:box.y+offset,width:box.width,height:box.height}))
        .find(candidate=>(!endpoint||(candidate.y>=35&&candidate.y+candidate.height<=height-42))
          &&!occupied.some(other=>candidate.x<other.x+other.width+7&&other.x<candidate.x+candidate.width+7
            &&candidate.y<other.y+other.height+3&&other.y<candidate.y+candidate.height+3));
      if(!next) label.remove();
      else {
        if(next.y!==box.y) label.setAttribute("transform",`translate(0 ${next.y-box.y})`);
        occupied.push(next);
      }
    }
  }
  function renderTrack({series,metric,description,fullHistory},stages,showStages,W,H) {
    const values=series.map(row=>row?.metrics?.[metric]).filter(Number.isFinite);
    let low=Math.min(...values),high=Math.max(...values),pad=(high-low)*.25 || Math.abs(high)*.1 || 1;
    low=Math.max(0,low-pad);
    high=Math.min(data.metrics[metric].maximum ?? Infinity,high+pad);
    const L=105,R=40,T=60,B=58,w=W-L-R,h=H-T-B;
    const x=index=>L+(series.length>1?index*w/(series.length-1):w/2), y=value=>T+h-(value-low)/(high-low)*h;
    let svg="", ticks="";
    for(let i=0;i<5;i++) {
      const v=low+(high-low)*i/4, yy=y(v);
      svg+=`<line x1="${L}" y1="${yy}" x2="${W-R}" y2="${yy}" class="chart-gridline" stroke-dasharray="3 5"/>`;
      ticks+=`<text class="chart-label" x="${L-13}" y="${yy+5}" text-anchor="end">${esc(num(v))}</text>`;
    }
    let previous=-1;
    series.forEach((row,i)=>{
      if(!Number.isFinite(row?.metrics?.[metric])) return;
      if(previous>=0) {
        const before=series[previous], gap=i>previous+1;
        const connect=fullHistory ? row.comparison_key && row.comparison_key===before.comparison_key : !gap;
        if(connect || before.referenceProject) svg+=`<polyline points="${x(previous)},${y(before.metrics[metric])} ${x(i)},${y(row.metrics[metric])}" fill="none" class="chart-line" stroke-width="2" ${gap || before.referenceProject?'stroke-dasharray="5 5"':""}/>`;
      }
      previous=i;
    });
    const last = series.length-1;
    const labelEvery = Math.max(1, Math.ceil(72 * last/w));
    const firstPoint = series.findIndex(row=>Number.isFinite(row?.metrics?.[metric]));
    const lastPoint = series.findLastIndex(row=>Number.isFinite(row?.metrics?.[metric]));
    series.forEach((row,i)=>{
      const value=row?.metrics?.[metric],xx=x(i);
      const anchor=series.length===1?"middle":i===0?"start":i===series.length-1?"end":"middle";
      const showLabel=i===0||i===last||(last-i>=labelEvery&&i%labelEvery===0);
      if(showStages&&showLabel) svg+=`<text class="chart-stage" data-label-priority="${i===last?3:i===0?2:1}" x="${xx}" y="${H-24}" text-anchor="${anchor}">${esc(stages[i])}</text>`;
      if(!Number.isFinite(value)) return;
      const display=row.referenceProject ? value.toFixed(3) : metricNumber(value,metric);
      const withUnit=row.referenceProject ? display+"%" : metric==="relative_speedup"?display+"×":display;
      const status=["confirmed","baseline","not_promoted"].includes(row.status)?row.status:"observed";
      const step=row.chartStep||stages[i], meta=data.metrics[metric];
      const description=`${step} · ${meta.label} ${display} ${meta.unit}`;
      const action=row.referenceProject ? `data-reference="${esc(row.referenceProject)}"` : `data-round="${esc(row.uid)}"`;
      svg+=`<circle class="chart-point point-${status}" tabindex="0" role="button" ${action} data-chart-step="${esc(step)}" data-chart-operation="${esc(row.chartOperation||"")}" data-chart-label="${esc(row.chartLabel||"")}" cx="${xx}" cy="${y(value)}" r="${row.status==="confirmed"?7:6}" aria-label="${esc(description)}，查看详情"><title>${esc(description)}</title></circle>`;
      if((row.chartLabel&&showLabel)||i===firstPoint||i===lastPoint) {
        svg+=`<text class="chart-value" aria-hidden="true" data-label-priority="${i===lastPoint?3:i===firstPoint?2:1}" x="${xx}" y="${y(value)-14}" text-anchor="${anchor}">${esc(withUnit)}</text>`;
      }
    });
    if(showStages)svg+=`<text class="chart-stage" x="${W-R}" y="${H-5}" text-anchor="end">迭代轮次</text>`;
    return `${svg}<g class="chart-axis" pointer-events="none"><rect width="${L-7}" height="${H}"/><rect width="100%" height="35"/>${ticks}${description?`<text class="chart-track-title" x="16" y="26">${esc(description)}</text>`:""}</g>`;
  }
  function renderRounds(rows) {
    const scenarios=new Map();
    data.iterations.filter(row=>!state.project||row.project===state.project).forEach(row=>scenarios.set(scenarioKey(row),`${state.project?"":projectTitle(row.project)+" · "}${scenarioLabel(row)}`));
    state.scene=options($("scenario-filter"),[["","全部场景"],...scenarios],state.scene);
    const operator = data.projects.find(p => p.id === state.project)?.trajectory?.operator;
    const visible=filteredRounds(rows).sort((a,b)=>{
      if (operator) {
        const candidate = row => Number(row.candidate_label?.match(/\d+/)?.[0] ?? row.round);
        const order = candidate(b) - candidate(a);
        if (order) return order;
      }
      return (Date.parse(b.recorded_at)||0)-(Date.parse(a.recorded_at)||0);
    });
    state.pageSize=[10,20,50].includes(Number(state.pageSize))?Number(state.pageSize):10;
    const pages=Math.max(1,Math.ceil(visible.length/state.pageSize));
    state.page=Math.max(1,Math.min(pages,Number.isInteger(state.page)?state.page:1));
    const offset=(state.page-1)*state.pageSize;
    const pageRows=visible.slice(offset,offset+state.pageSize);
    $("page-size").value=String(state.pageSize);
    $("page-prev").disabled=state.page<=1; $("page-next").disabled=state.page>=pages;
    $("page-number").textContent=`第 ${state.page} / ${pages} 页`;
    $("page-summary").textContent=visible.length?`共 ${visible.length} 条 · 显示 ${offset+1}–${offset+pageRows.length} 条`:"共 0 条";
    $("round-count").textContent=`${visible.length} RECORDS`; $("round-empty").hidden=visible.length>0;
    $("rounds-body").innerHTML=pageRows.map(row=>`<tr><td><span class="round-code">${esc(row.candidate_label || (String(row.round).startsWith("Baseline")?"BASELINE":"R"+row.round))}</span><span class="cell-sub">${esc(scenarioLabel(row))}${!state.project?" · "+esc(projectTitle(row.project)):""}</span>${row.recorded_at?`<time class="cell-sub" datetime="${esc(row.recorded_at)}">${esc(date(row.recorded_at))}</time>`:""}</td><td><span class="change-title">${esc(row.title)}</span><span class="explanation">${esc(row.summary||row.hypothesis||"尚未记录优化意图")}</span></td><td><span class="metric-value">${roundMetric(row)}</span></td><td>${pill(row.status)}<span class="cell-sub">${esc(row.source_status||"")}</span></td><td><span class="link-count">${row.knowledge_refs?.length||0} 经验 · ${row.change_refs?.length||0} 变更</span></td><td><button class="text-button" data-round="${esc(row.uid)}">审阅 ↗</button></td></tr>`).join("");
  }
  function renderBenchmarks() {
    const range = values => (Array.isArray(values) ? values : [values]).map(num).join(" / ");
    const slaLabel = metric => ({mean_ttft_ms:"平均 TTFT", mean_tpot_ms:"平均 TPOT"}[metric] || metric);
    const cards = Object.entries(data.benchmarks || {}).map(([id, profile]) => {
      let lines = [];
      switch (profile.mode) {
        case "fixed_matrix":
          lines = (profile.scenarios || []).map(s => `输入 ${num(s.input_tokens)} / 输出 ${num(s.output_tokens)} token`);
          lines.push(`并发 ${range(profile.concurrency)}`, `每点默认 ${num(profile.default_measured_requests_per_concurrency)} × 并发条请求`);
          break;
        case "sla_concurrency_search":
          lines = (profile.scenarios || []).map(s =>
            `${num(s.input_tokens)} → ${num(s.output_tokens)} token · ${slaLabel(s.sla_metric)} ≤ ${num(s.limit_ms)} ms`);
          lines.push(`独立搜索并发 · 每点 ${num(profile.measured_requests_per_concurrency)} × 并发条请求`);
          break;
        case "cold_prefill_and_sustained_decode": {
          const {prefill = {}, decode = {}} = profile;
          lines = [
            `冷 Prefill · ${range(prefill.context_tokens)} token · C${num(prefill.concurrency)} · ${num(prefill.duration_seconds)} s`,
            `持续 Decode · ${range(decode.context_tokens)} token · 并发 ${range(decode.concurrency)}`,
            `每格 ${num(decode.duration_seconds)} s · 生成上限 ${num(decode.max_tokens_per_request)} token`,
          ];
          break;
        }
        case "agentx_trace_concurrency_search":
          lines = [
            `${num(profile.dataset_traces)} 条轨迹 · 种子 ${num(profile.seed)} · 每点 ${num(profile.measured_duration_seconds)} s`,
            ...Object.entries(profile.sla || {}).map(([metric, threshold]) => `${slaLabel(metric)} ≤ ${num(threshold)} ms`),
            `每 lane 追加 ${num(profile.warmup_requests_per_lane)} 条预热请求`,
          ];
          break;
      }
      return `<article class="knowledge-card"><h3>${esc(profile.title || id)}</h3><p class="profile-id">${esc(id)}@${esc(profile.version)}</p><p>${lines.map(esc).join("<br>")}</p></article>`;
    });
    $("benchmark-grid").innerHTML = cards.join("") || '<div class="empty">当前快照没有测试基准。</div>';
    const guide = data.benchmark_guide;
    $("benchmark-guide").innerHTML = guide?.available
      ? `<p><button class="outline-button" data-document="${esc(guide.path)}">查看运行说明 ↗</button></p>` : "";
  }
  function renderKnowledge(items) {
    options($("knowledge-filter"),[["","全部经验类别"],...Object.entries(categories)],state.category);
    const filtered=items.filter(item=>!state.category||item.category===state.category);
    $("knowledge-grid").innerHTML=filtered.map(item=>{
      return `<article class="knowledge-card"><div><span class="pill ${item.category==="confirmed"?"confirmed":"proposed"}">${esc(categories[item.category]||item.category)}</span></div><h3>${esc(item.title)}</h3><p>${esc(item.summary)}</p><footer>${usageButton(item)}<button class="text-button" data-knowledge="${esc(item.id)}">查看来源 ↗</button></footer></article>`;
    }).join("") || '<div class="empty">尚无匹配的经验记录。</div>';
  }
  const evolutionOwner = item => item.source_project||item.project||"__global__";
  const evolutionOwnerLabel = item => evolutionOwner(item)==="__global__"?"全局框架 · 未指定来源项目":projectTitle(evolutionOwner(item));
  function frameworkLabels(item) {
    if(item.frameworks?.length)return item.frameworks;
    const labels=new Set();
    (item.files||[]).forEach(path=>{
      const first=path.split("/")[0];
      if(["DeepResearchRSI","ReproduceRSI","OptimizationRSI"].includes(first))labels.add(first);
      else if(first==="dashboard")labels.add("Dashboard");
      else if(first==="skills")labels.add("Skills 技能");
      else if(first==="core"||first==="policies")labels.add("RSI 核心与评估");
      else if(first==="knowledge")labels.add("知识与方法论");
      else if(first==="framework.md"||first==="README.md")labels.add("BestPracticesRSI 流程");
    });
    return [...labels].length?[...labels]:["未标注框架模块"];
  }
  const filteredChanges = items => items.filter(item=>(!state.evolutionOwner||evolutionOwner(item)===state.evolutionOwner)&&(!state.evolutionFramework||frameworkLabels(item).includes(state.evolutionFramework)));
  function renderChanges(items) {
    const projects=data.projects.filter(p=>!state.project||p.id===state.project);
    const owners=[["__global__","公共改进 / 来源未登记"],...projects.map(p=>[p.id,[p.title,experimentName(p.trajectory?.operator)].filter(Boolean).join(" · ")])];
    state.evolutionOwner=options($("evolution-owner-filter"),[["","全部项目与公共改进"],...owners],state.evolutionOwner);
    const frameworks=[...new Set(items.flatMap(frameworkLabels))];
    state.evolutionFramework=options($("evolution-framework-filter"),[["","全部框架"],...frameworks.map(x=>[x,x])],state.evolutionFramework);
    const visible=filteredChanges(items);
    const renderItem=item=>`<article class="evolution-item"><div class="evolution-meta"><span>${esc(date(item.recorded_at))}</span>${pill(item.status)}</div><h3>${esc(item.title)}</h3><p class="evolution-framework"><strong>演进的框架：</strong>${esc(frameworkLabels(item).join(" / "))}${item.frameworks?.length?"":"（按变更文件分类）"}</p><p><strong>具体改变：</strong>${esc(item.summary||"未记录具体改变")}</p><p><strong>推动原因：</strong>${esc(item.rationale||"未记录推动原因")}</p><p><strong>验证情况：</strong>${esc(item.validation||"未记录验证")}</p><details><summary>影响文件</summary><p class="cell-sub">${esc((item.files||[]).join(" · "))}</p></details><button class="text-button" data-change="${esc(item.id)}">查看关联轮次与证据 ↗</button></article>`;
    const scopedProjects=projects.filter(p=>!state.evolutionOwner||state.evolutionOwner===p.id);
    $("changes-list").innerHTML=scopedProjects.map(project=>{
      const contributed=visible.filter(item=>evolutionOwner(item)===project.id);
      return `<section class="evolution-group" data-evolution-project="${esc(project.id)}"><h2>${esc(project.title)} <span class="count-tag">${contributed.length} 条</span></h2><p class="muted">该项目推动的框架演进</p>${contributed.map(renderItem).join("")||'<p class="empty">当前筛选下未找到该项目登记的框架演进。项目性能优化不自动算作框架演进，来源未登记的变更列在公共区。</p>'}</section>`;
    }).join("");
    const common=visible.filter(item=>evolutionOwner(item)==="__global__");
    if(!state.evolutionOwner||state.evolutionOwner==="__global__")$("changes-list").innerHTML+=`<section class="evolution-group"><h2>公共框架改进 / 来源项目未登记 <span class="count-tag">${common.length} 条</span></h2><p class="muted">这些记录未明确填写由哪个项目推动，不自动分摊到各项目。</p>${common.map(renderItem).join("")||'<p class="empty">当前筛选下无公共变更。</p>'}</section>`;
    $("evolution-count").textContent=`${visible.length} 条变更 · ${scopedProjects.length} 个项目`;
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
  function openRound(uid, chartStep=null, operation="", chartLabel="") {
    const row=data.iterations.find(item=>item.uid===uid);if(!row)return;
    const baseline=data.iterations.find(item=>item.project===row.project&&item.id===row.baseline_id);
    const comparable=baseline&&baseline.status==="baseline"&&row.comparison_key&&baseline.comparison_key===row.comparison_key&&baseline.workload===row.workload;
    const metrics=Object.entries(data.metrics).filter(([key])=>Number.isFinite(row.metrics?.[key])).map(([key,meta])=>{
      let difference="";const value=row.metrics?.[key],base=baseline?.metrics?.[key];
      if(comparable&&typeof value==="number"&&typeof base==="number") {
        const accuracy=key==="accuracy_pct";
        const delta=accuracy ? `${num(value-base)} 个百分点` : base>0 ? `${num((value/base-1)*100)}%` : "";
        if(delta)difference=`<small>${accuracy?"与基准的准确率差值":"相对基准观测差异"} ${delta} · ${meta.direction==="higher"?"越高越好":"越低越好"}</small>`;
      }
      return `<div><small>${esc(meta.label)} · ${esc(meta.unit)}</small><strong>${metricNumber(value,key)}</strong>${difference}</div>`;
    }).join("");
    const uses = new Map((row.knowledge_uses || []).map(use => [use.ref, use.usage]));
    const relatedK = (row.knowledge_refs || []).map(ref => {
      const item = data.knowledge.find(k => k.id === ref);
      const usage = uses.get(ref);
      const link = item ? `<button class="source-button" data-knowledge="${esc(ref)}">◇ ${esc(item.title)}</button>`
        : `<p class="missing">经验引用不可用：${esc(ref)}</p>`;
      return link + (usage ? `<p class="knowledge-use-note">实际用法：${esc(usage)}</p>` : "");
    }).join("");
    const relatedC=(row.change_refs||[]).map(ref=>{const c=data.changes.find(c=>c.id===ref);return c?`<button class="source-button" data-change="${esc(ref)}">⌘ ${esc(c.title)}</button>`:`<p class="missing">变更引用不可用：${esc(ref)}</p>`;}).join("");
    dialog(`${chartStep?"图内迭代 "+chartStep+" · 原始记录 ":""}ROUND ${row.round} · ${row.workload}`,row.title,
      `${pill(row.status)}<span class="muted"> · ${esc(projectTitle(row.project))} · ${esc(date(row.recorded_at))}</span>`+
      section("本轮优化操作",`${operation?`<p><strong>配置操作：</strong>${esc(operation)}</p>`:""}${chartLabel?`<p><strong>测点附注：</strong>${esc(chartLabel)}</p>`:""}<p><strong>${esc(row.title)}</strong></p><p>${esc(row.summary||row.hypothesis||"未记录操作说明")}</p>`)+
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
  function usageButton(item) {
    if (!Number.isInteger(item.usage_count)) return '<span class="muted">使用次数待同步</span>';
    return `<button class="usage-button" data-knowledge-usage="${esc(item.id)}" aria-label="查看 ${esc(item.title)} 的使用记录"><span aria-hidden="true">↗</span> 使用 ${num(item.usage_count)} 次</button>`;
  }
  function openKnowledgeUsage(id) {
    const item = data.knowledge.find(k => k.id === id);
    if (!item) return;
    const grouped = new Map();
    for (const use of item.uses || []) {
      if (!grouped.has(use.project)) grouped.set(use.project, []);
      grouped.get(use.project).push(use);
    }
    const groups = [...grouped].map(([project, uses]) => section(
      `${projectTitle(project)} · ${uses.length} 次`,
      uses.map(use => `<article class="knowledge-use-row"><button class="source-button" data-round="${esc(use.uid)}">R${esc(use.round)} · ${esc(use.title)}</button><p class="cell-sub">${esc(use.workload)} · ${esc(date(use.recorded_at))}</p><p class="knowledge-use-note">${esc(use.usage)}</p></article>`).join("")
    )).join("");
    dialog(`使用记录 · ${num(item.usage_count ?? 0)} 次`, item.title, groups || '<p class="missing">暂无登记的实际使用记录。</p>');
  }
  function openChange(id) {
    const item=data.changes.find(c=>c.id===id);if(!item)return;
    const related=data.iterations.filter(row=>row.change_refs?.includes(id));
    dialog("FRAMEWORK EVOLUTION",item.title,pill(item.status)+section("来源项目与涉及框架",`<p>来源项目：${esc(evolutionOwnerLabel(item))}</p><p>涉及框架：${esc(frameworkLabels(item).join(" / "))}${item.frameworks?.length?"":"（按变更文件分类）"}</p>`)+section("变更与原因",`<p>${esc(item.summary||"未记录")}</p><p>${esc(item.rationale||"")}</p>`)+section("验证与影响范围",`<p>${esc(item.validation||"尚未记录验证")}</p><p class="note">文档实施、代码实现和目标机效果是不同状态。Git 是否提交请查看框架演进页面。</p>`)+section("关联轮次",related.map(row=>`<button class="source-button" data-round="${esc(row.uid)}">R${esc(row.round)} · ${esc(row.title)}</button>`).join("")||'<p class="missing">尚无显式关联轮次。</p>')+section("文件与证据",sourceButtons([...(item.file_links||[]),...(item.evidence_links||[]),item.source])));
  }
  const markdown = typeof window.markdownit === "function" ? window.markdownit({html: false}) : null;
  if (markdown) {
    markdown.renderer.rules.link_open = (tokens, index, options, env, renderer) => {
      const token = tokens[index];
      let href;
      try { href = new URL(token.attrGet("href"), env.sourceUrl); } catch (_) {}
      if (href && ["http:", "https:", "mailto:"].includes(href.protocol)) {
        token.attrSet("href", href.href);
        token.attrSet("target", "_blank");
        token.attrSet("rel", "noopener noreferrer");
      } else {
        token.attrs = token.attrs.filter(([name]) => name !== "href");
      }
      return renderer.renderToken(tokens, index, options);
    };
    markdown.renderer.rules.image = (tokens, index, options, env, renderer) =>
      esc(renderer.renderInlineAsText(tokens[index].children, options, env));
    markdown.renderer.rules.table_open = () => '<div class="table-scroll"><table>\n';
    markdown.renderer.rules.table_close = () => '</table></div>\n';
  }

  function documentPreview(path) {
    const doc=data.documents[path];if(!doc)return '<p class="missing">该来源在当前快照中不可用。</p>';
    const metadata = `<p class="muted">SHA256 ${esc(doc.sha256)}${doc.truncated?" · 仅显示前 120 KB":""}</p>`;
    if (!markdown || !/\.md$/i.test(path)) return metadata + `<pre class="document-content">${esc(doc.text)}</pre>`;
    const repoPath = path.split("/").map(encodeURIComponent).join("/");
    const sourceUrl = `https://github.com/taishan1994/BestPracticesRSI/blob/main/${repoPath}`;
    return metadata + `<div class="document-content markdown-content">${markdown.render(doc.text, {sourceUrl})}</div>`;
  }
  function openReference(projectId) {
    const op=data.projects.find(p=>p.id===projectId)?.trajectory?.operator;
    const ref=op?.reference;
    if (!ref) return;
    const rows=ref.shapes.map(([n,a,b])=>`<tr><td>${esc(n)}</td><td>${a.toFixed(6)}</td><td>${b.toFixed(6)}</td><td>${(a/b).toFixed(3)}×</td></tr>`).join("");
    dialog("PyTorch Eager · GPU "+op.gpu,"原始实现 · "+ref.score.toFixed(3)+"%",
      `<p>${esc(ref.date)} 补测 · 六档延迟几何均值 ${ref.ms.toFixed(3)} ms。与历史保留版本 ${esc(op.candidate)} 对照，约加速 ${ref.speedup.toFixed(3)}×。</p>
      <div class="table-wrap"><table><thead><tr><th>T</th><th>原始 (ms)</th><th>${esc(op.candidate)} (ms)</th><th>加速比</th></tr></thead><tbody>${rows}</tbody></table></div>`
      +section("源码与计时日志",sourceButtons(ref.files.map(path=>({path,available:Boolean(data.documents[path])})))));
  }
  document.addEventListener("click",event=>{
    const node=event.target.closest("[data-reference],[data-round],[data-knowledge],[data-knowledge-usage],[data-change],[data-document],[data-view]");if(!node)return;
    if(node.dataset.view){state.view=node.dataset.view;render();}
    else if(node.dataset.reference)openReference(node.dataset.reference);
    else if(node.dataset.round)openRound(node.dataset.round,node.dataset.chartStep||null,node.dataset.chartOperation||"",node.dataset.chartLabel||"");
    else if(node.dataset.knowledge)openKnowledge(node.dataset.knowledge);
    else if(node.dataset.knowledgeUsage)openKnowledgeUsage(node.dataset.knowledgeUsage);
    else if(node.dataset.change)openChange(node.dataset.change);
    else if(node.dataset.document)dialog("SOURCE / 原始记录",node.dataset.document,documentPreview(node.dataset.document));
  });
  $("chart").addEventListener("keydown",event=>{
    const point=event.target.closest(".chart-point");
    if(!point||(event.key!=="Enter"&&event.key!==" ")) return;
    event.preventDefault();
    if(point.dataset.reference) return openReference(point.dataset.reference);
    const {round,chartStep,chartOperation,chartLabel}=point.dataset;
    openRound(round,chartStep,chartOperation,chartLabel);
  });
  $("close-dialog").onclick=()=>$("detail-dialog").close();
  $("detail-dialog").addEventListener("click",event=>{if(event.target===$("detail-dialog")){const rect=event.target.getBoundingClientRect();if(event.clientX<rect.left||event.clientX>rect.right||event.clientY<rect.top||event.clientY>rect.bottom)event.target.close();}});
  [["project-filter","project"],["status-filter","status"],["knowledge-filter","category"],["scenario-filter","scene"],["evolution-owner-filter","evolutionOwner"],["evolution-framework-filter","evolutionFramework"],["chart-group-filter","chartGroup"],["chart-metric-filter","chartMetric"]].forEach(([id,key])=>$(id).addEventListener("change",()=>{state[key]=$(id).value;state.page=1;if(key==="project"){state.scene="";state.chartGroup="";state.evolutionOwner="";state.evolutionFramework="";}render();}));
  $("operator-results").addEventListener("click", event => {
    const link = event.target.closest("a");
    if (!link || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    const url = new URL(link.href);
    Object.assign(state, {project:url.searchParams.get("project"), scene:"", chartGroup:"", search:"", status:"", page:1});
    history.replaceState(null, "", url);
    render();
  });
  $("search").addEventListener("input",()=>{state.search=$("search").value;state.page=1;render();$("search").focus();});
  $("page-prev").onclick=()=>{state.page--;render();};
  $("page-next").onclick=()=>{state.page++;render();};
  $("page-size").onchange=()=>{state.pageSize=Number($("page-size").value);state.page=1;render();};
  $("chart-zoom").onclick=event=>{
    chartZoom = !chartZoom;
    event.currentTarget.setAttribute("aria-pressed", String(chartZoom));
    renderChart();
  };
  $("chart-track-filter").onchange=event=>{chartTrack=event.currentTarget.value;renderChart();};
  $("chart").addEventListener("scroll", pinChartAxes, {passive:true});
  new ResizeObserver(()=>{
    if ($("chart").clientWidth && $("chart").clientWidth!==chartWidth) renderChart();
  }).observe($("chart"));
  $("export-review").onclick=()=>{
    const rows=filteredRounds(rounds());
    let text=`# BestPracticesRSI 视图摘要\n\n快照：${data.generated_at}\n项目：${projectTitle(state.project)}\n筛选：${state.search||"无"}\n场景：${state.scene||"全部"}\n状态：${state.status||"全部"}\n轮次导出包含全部筛选结果，不受分页限制。\n\n`;
    if(state.view==="iterations")rows.forEach(row=>{text+=`## R${row.round} · ${row.title}\n\n场景：${row.workload}\n判定：${row.source_status}\n${row.summary||""}\n来源：${row.source.path}${row.source_line?":"+row.source_line:""}\n指标：${JSON.stringify(row.metrics)}\n\n`;});
    if(state.view==="knowledge")knowledge().filter(k=>!state.category||k.category===state.category).forEach(k=>{text+=`## ${k.title}\n\n类别：${categories[k.category]||k.category}\n来源：${k.source.path}\n${k.summary}\n\n`;});
    if(state.view==="hardware")text+="## 硬件报告\n\n"+JSON.stringify((data.hardware||[]).filter(r=>(!state.project||r.project===state.project)&&searchable(r)),null,2)+"\n";
    if(state.view==="changes")filteredChanges(changes()).forEach(c=>{text+=`## ${c.title}\n\n来源项目：${evolutionOwnerLabel(c)}\n涉及框架：${frameworkLabels(c).join(" / ")}\n状态：${labels[c.status]}\n${c.summary}\n验证：${c.validation||"未记录"}\n来源：${c.source.path}\n\n`;});
    const url=URL.createObjectURL(new Blob([text],{type:"text/markdown;charset=utf-8"}));const a=document.createElement("a");a.href=url;a.download="rsi-review.md";a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);
  };
  function connection(ok,message) {$("live-text").textContent=message;$("live-text").parentElement.classList.toggle("error",!ok);}
  async function refresh() {
    try {const response=await fetch("/api/snapshot",{cache:"no-store",signal:AbortSignal.timeout(30000)});if(!response.ok)throw Error(response.status);const next=await response.json();
      // A half-written record does not erase the previous coherent view.
      if(next.warnings.length>data.warnings.length){connection(false,`记录不完整 · 保留上次视图（${next.warnings.length} 条提示）`);return;}
      if(next.version!==data.version){data=next;render();}connection(true,`实时 · ${new Date().toLocaleTimeString("zh-CN",{timeZone:"Asia/Shanghai",hour12:false})} 已同步`);
    }catch(_){connection(false,"连接中断 · 保留上次视图，正在重试");}
    finally{setTimeout(refresh,3000);}
  }
  render();connection(true,live?"实时只读 · 每 3 秒检查":"离线快照 · 重新导出后更新");
  if(live)setTimeout(refresh,3000);
})();
