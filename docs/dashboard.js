(() => {
  'use strict';
  // PortSwitch-SR, Section VI, cell- and converter-level accuracy tables.
  // The two converter errors follow the table headings, including i_avg.
  const reference = {
    TNPC: { title: 'T 型中点箝位半桥', x: '99.98%', s: '99.97%', error: '2.00 × 10⁻⁵ kA' },
    NPC:  { title: '中点箝位半桥', x: '99.98%', s: '99.96%', error: '2.60 × 10⁻⁵ kA' },
    ANPC: { title: '有源中点箝位半桥', x: '100.00%', s: '99.99%', error: '6.00 × 10⁻⁶ kA' },
    VSC:  { title: '三相两电平储能 VSC', x: '100.00%', s: '99.91%', error: 'i_rms  1.77 × 10⁻⁶\ni_avg  4.85 × 10⁻⁵' }
  };
  const stateNames = { done: '已完成', running: '进行中', blocked: '受阻', pending: '待开展' };
  const find = id => document.getElementById(id);
  const defaultSummary = find('summary').textContent;
  const formatDate = new Intl.DateTimeFormat('sv-SE', {
    timeZone: 'Asia/Shanghai', year: 'numeric', month: '2-digit', day: '2-digit',
    hour: '2-digit', minute: '2-digit', second: '2-digit', hourCycle: 'h23'
  });
  let snapshot;
  let lastData;
  let view = 'accuracy';

  function el(tag, className, value) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (value != null) node.textContent = value;
    return node;
  }
  const list = value => Array.isArray(value) ? value.filter(item => item && typeof item === 'object') : [];
  const date = value => Number.isFinite(Date.parse(value)) ? formatDate.format(new Date(value)) : value || '未记录';
  const validPct = value => Number.isFinite(value) && value >= 0 && value <= 100;
  const validCount = n => Number.isSafeInteger(n) && n >= 0;
  const samples = n => validCount(n) ? n.toLocaleString('en-US') : '—';
  const errorsText = n => validCount(n) ? samples(n) : '待测';
  function percent(value, errors) {
    if (!validPct(value)) return '—';
    const rounded = value.toFixed(4);
    if (rounded === '100.0000' && (value < 100 || errors > 0)) return '<100%';
    return rounded + '%';
  }
  const state = value => Object.hasOwn(stateNames, value) ? value : 'pending';
  function badge(value) {
    return el('span', 'badge ' + state(value), Object.hasOwn(stateNames, value) ? stateNames[value] : '暂无状态');
  }
  function field(title, pairs) {
    const box = el('div', 'field');
    box.append(el('span', 'field-title', title));
    for (const [label, value] of pairs) {
      const line = el('div', 'metric');
      if (label) line.append(el('span', '', label));
      line.append(el('strong', value === '—' ? 'missing' : '', value));
      box.append(line);
    }
    return box;
  }
  // The X limit uses integer label counts, never rounded accuracy.
  function grade(n) {
    if (!validCount(n)) return 'waiting';
    return n > 9 ? 'failed' : n > 0 ? 'within' : 'zero';
  }
  function checkX(model) {
    const counts = [['单步', model.xErrors], ['递推', model.feedbackXErrors]];
    if (Object.hasOwn(model, 'transferXErrors')) counts.push(['迁移', model.transferXErrors]);
    const result = counts.every(([, n]) => validCount(n)) ? grade(Math.max(...counts.map(v => v[1]))) : 'waiting';
    const check = el('div', 'x-check ' + result);
    const legend = { failed: 'X 超限', zero: '仅已测轨迹 X 零错', within: 'X 容差内', waiting: 'X 待测' };
    check.append(el('strong', '', legend[result]));
    const detail = el('div', 'x-counts');
    for (const [label, n] of counts) {
      const item = el('span', '', label + ' ');
      item.append(el('b', grade(n), errorsText(n)));
      detail.append(item);
    }
    check.append(detail);
    return { result, check };
  }
  // The public snapshot supplies paired validation counts per method. Never
  // substitute a fit score or a held-out test result for missing validation.
  // Each paired count row holds false ON, false OFF, fixed and newly wrong.
  function addBreakdown(note, method) {
    const slices = list(method.slices);
    if (!slices.length) return;
    const details = el('details', 'breakdown');
    details.append(el('summary', '', '逐器件 X 错误'));
    const chooser = el('select');
    chooser.setAttribute('aria-label', method.name + ' 的种子和工况');
    slices.forEach((v, i) => chooser.add(new Option(v.label || (v.seed == null ? '工况 ' + v.group : '种子 ' + v.seed + ' · 工况 ' + v.group), i)));
    const table = el('table');
    const head = el('tr');
    for (const heading of ['器件', '误导通', '漏导通', '修复', '新增']) head.append(el('th', '', heading));
    table.createTHead().append(head);
    const mode = el('select');
    mode.setAttribute('aria-label', method.name + ' 的回放方式');
    mode.add(new Option('单步', 'step'));
    mode.add(new Option('递推', 'feedback'));
    const body = table.createTBody();
    const coverage = el('p', 'coverage');
    coverage.setAttribute('aria-live', 'polite');
    const update = () => {
      const data = slices[chooser.selectedIndex]?.[mode.value];
      const rows = document.createDocumentFragment();
      if (Array.isArray(data)) data.forEach((counts, i) => {
        if (!Array.isArray(counts) || counts.length !== 4) return;
        const row = el('tr');
        row.append(el('th', '', 'S' + (i + 1)));
        counts.forEach((n, j) => row.append(el('td', validCount(n) && n > 0 ?
          (j === 2 ? 'zero' : 'failed') : '', errorsText(n))));
        rows.append(row);
      });
      body.replaceChildren(rows);
      const complete = Array.isArray(data) && data.length > 0 && data.every(row =>
        Array.isArray(row) && row.length === 4 && row.every(validCount) &&
        row[3] <= row[0] + row[1]);
      const clean = complete ? data.filter(([on, off, fixed, added]) => on + off + fixed === added) : [];
      const protectedCount = clean.filter(row => row[3] === 0).length;
      coverage.textContent = !complete ? '逐器件数据不全' : clean.length ?
        '原零错通道保持 ' + protectedCount + ' / ' + clean.length : '基线各通道均有错误';
      coverage.className = 'coverage' + (protectedCount < clean.length ? ' failed' : '');
    };
    chooser.addEventListener('change', update);
    mode.addEventListener('change', update);
    update();
    if (slices[0].label && !method.paired) details.append(el('p', '', '修复与新增以同一模型的单步结果为基准。'));
    details.append(chooser, mode, table, coverage);
    note.append(details);
  }

  function renderSearch(search) {
    const show = !!search && typeof search === 'object' && !Array.isArray(search);
    find('search').hidden = find('search-link').hidden = !show;
    if (!show) return;
    const groups = list(search.series);
    const batch = find('batch');
    find('batch-label').hidden = !groups.length;
    if (groups.length) {
      const current = batch.value;
      batch.replaceChildren(...groups.map(b => new Option(b.title, b.id)));
      search = groups.find(b => b.id === current) || groups[0];
      batch.value = search.id;
    }
    const visibleText = value => typeof value === 'string'
      && !/(?:[a-z]:[\\/]|\\\\|file:\/\/|\/(?:home|Users|mnt|tmp|private|var|opt)\/)/i.test(value)
      ? value.trim() : '';
    const runs = (n, total) => samples(n) + ' / ' + samples(total);
    find('search-title').textContent = visibleText(search.title);
    find('search-note').textContent = visibleText(search.note);
    const stats = find('search-stats');
    stats.replaceChildren();
    for (const [label, value] of [
      ['进程数', samples(search.parallel)], ['每种方法的标签数', samples(search.labels)],
      ['已完成', runs(search.done, search.total)]
    ]) {
      if (value === '—' || value === '— / —') continue;
      const item = el('span', '', label + ' ');
      item.append(el('strong', '', value));
      stats.append(item);
    }
    const fragment = document.createDocumentFragment();
    for (const method of list(search.methods)) {
      const row = el('article', 'method-grid method');
      const title = el('div', 'method-title');
      title.append(el('h3', '', visibleText(method.name) || '未命名方法'));
      const rank = batchGrade(search, method);
      const legend = { failed: 'X 超限', zero: '本批 X 零错', within: 'X 容差内', waiting: 'X 待测' };
      title.append(el('small', rank === 'waiting' ? 'missing' : rank, legend[rank]));
      const progress = field(method.derived ? '已评估 / 总折数' : '已完成 / 总试验', [['', runs(method.runs, method.total)]]);
      if (Number.isSafeInteger(method.total) && method.total > 0 &&
          Number.isSafeInteger(method.runs) && method.runs >= 0 && method.runs <= method.total) {
        const bar = el('progress');
        bar.setAttribute('aria-hidden', 'true');
        bar.max = method.total;
        bar.value = method.runs;
        progress.append(bar);
      }
      const errors = field('递推错误数', [['X', errorsText(method.xErrors)], ['S', errorsText(method.sErrors)]]);
      errors.classList.add('error-pair');
      if (validCount(method.xErrors) && rank !== 'waiting') {
        errors.querySelector('.metric').classList.add(rank);
      }
      const nodes = Number.isFinite(method.nodes) && method.nodes >= 0
        ? method.nodes.toLocaleString('en-US', { maximumFractionDigits: 2 }) : '—';
      const complexity = field('表达式节点数', [['', nodes]]);
      const note = el('div', 'note', visibleText(method.note) || '');
      addBreakdown(note, method);
      row.append(title, progress, errors, complexity, note);
      fragment.append(row);
    }
    if (!fragment.childElementCount) fragment.append(el('p', 'empty', '暂无分方法试验记录，X 待测。'));
    find('methods').replaceChildren(fragment);
  }
  function renderModels(data) {
    const isAcc = view === 'accuracy';
    const actualHeading = isAcc ? '新版单步实测' : '新版闭环实测';
    find('actual-heading').textContent = actualHeading;
    const fragment = document.createDocumentFragment();
    const totals = { failed: 0, within: 0, zero: 0, waiting: 0 };
    for (const [name, ref] of Object.entries(reference)) {
      const model = data.models?.[name] || {};
      const { result, check } = checkX(model);
      totals[result]++;
      const row = el('article', 'row');
      const title = el('div', 'model');
      const heading = el('h3', '', name === 'VSC' ? '储能 VSC' : name);
      heading.title = ref.title;
      title.append(heading, badge(model.state));
      const note = el('div', 'note');
      note.append(el('p', '', model.note || '暂无核验记录'));
      if (model.trial) {
        const trial = el('p', 'trial');
        trial.append(el('b', '', '回放'), ' ' + model.trial);
        note.append(trial);
      }
      addBreakdown(note, { name, slices: model.slices });
      const stats = field('样本数', [['训练', samples(model.train)], ['测试', samples(model.test)]]);
      const paper = field('论文报告值', isAcc ? [['X', ref.x], ['S', ref.s]] : [['', ref.error]]);
      const hasError = (typeof model.rmse === 'string' && model.rmse.trim() !== '' && model.rmse !== '—')
        || (Number.isFinite(model.rmse) && model.rmse >= 0);
      const actual = field(actualHeading, isAcc
        ? [['X', percent(model.x, model.xErrors)], ['S', percent(model.s)]]
        : [['', hasError ? model.rmse : '—']]);
      actual.classList.add('actual');
      row.append(title, check, stats, paper, actual, note);
      fragment.append(row);
    }
    find('rows').replaceChildren(fragment);
    find('count').replaceChildren(
      el('b', totals.failed ? 'failed' : '', 'X 超限 ' + totals.failed + ' 项'),
      el('span', '', '容差内非零 ' + totals.within + ' 项'),
      el('span', '', '已测轨迹零错 ' + totals.zero + ' 项'),
      el('span', '', '待测 ' + totals.waiting + ' 项')
    );
    find('key').textContent = isAcc
      ? 'X 为二值开关准确率，S 为导通路径准确率。新版列为整工况留出的单步实测值，训练样本数含验证窗。新旧划分不同，准确率仅供对照。'
      : '闭环 RMSE 衡量仿真电流与详细模型电流的均方根误差。储能 VSC 按论文表头列出 i_rms 与 i_avg。“—” 表示尚无可比数据。';
  }
  function renderWork(id, items) {
    const fragment = document.createDocumentFragment();
    for (const item of items) {
      const li = el('li', state(item.state));
      const label = el('div', 'label');
      label.append(el('h3', '', item.name), badge(item.state));
      li.append(label);
      if (item.note) li.append(el('p', '', item.note));
      fragment.append(li);
    }
    if (!items.length) fragment.append(el('li', 'empty', '暂无记录'));
    find(id).replaceChildren(fragment);
  }
  function openMethod(item, sliceIndex) {
    find('batch').value = item.batch;
    renderSearch(snapshot.search);
    const details = find('methods').children[item.method]?.querySelector('details');
    if (details) {
      details.open = true;
      if (item.seed != null && sliceIndex == null) {
        const batch = snapshot.search.series.find(b => b.id === item.batch);
        sliceIndex = batch.methods[item.method].slices.findIndex(v => v.seed === item.seed);
      }
      if (Number.isInteger(sliceIndex) && sliceIndex >= 0) {
        const selector = details.querySelector('select');
        selector.selectedIndex = sliceIndex;
        selector.dispatchEvent(new Event('change'));
      }
    }
    find('search').scrollIntoView({ block: 'start' });
    if (details) details.querySelector('summary').focus({ preventScroll: true });
  }
  function historyCounts(search, ref, item) {
    const batch = list(search?.series).find(b => b.id === ref?.batch);
    const method = list(batch?.methods)[ref?.method];
    const selected = ref?.seed != null;
    const current = ref?.batch === item.batch;
    if (current && item.seed != null && (!selected || ref.seed !== item.seed)) return;
    if (selected && (!method || item.seeds?.length !== 1 || item.seeds[0] !== ref.seed ||
        !Array.isArray(batch.seeds) || !batch.seeds.includes(ref.seed) ||
        batch.channels !== item.channels || batch.labels !== batch.seeds.length * item.labels ||
        pairedCounts(batch, method) == null)) return;
    if (!validCount(method?.total) || !method.total || method.runs !== method.total ||
        list(method.slices).length !== method.total || !validCount(item.labels) || !item.labels ||
        !validCount(item.channels) || !item.channels || !Array.isArray(item.groups) ||
        !item.groups.length || !Array.isArray(item.seeds) || !item.seeds.length ||
        new Set(item.seeds).size !== item.seeds.length ||
        new Set(item.groups).size !== item.groups.length ||
        (!selected && (batch.labels !== item.labels * item.seeds.length ||
          method.total !== item.seeds.length * item.groups.length)) ||
        (selected && method.total !== batch.seeds.length * item.groups.length)) return;
    let first;
    for (const seed of item.seeds) {
      const counts = { errors: 0, clean: 0, kept: 0 };
      for (const group of item.groups) {
        const entries = method.slices.filter(x => x.seed === seed && x.group === group);
        if (entries.length !== 1) return;
        const { step, feedback } = entries[0];
        if (!Array.isArray(step) || step.length !== item.channels ||
            JSON.stringify(step) !== JSON.stringify(feedback)) return;
        for (const row of step) {
          if (!Array.isArray(row) || row.length !== 4 || !row.every(validCount)) return;
          const [on, off, fixed, added] = row;
          if (added > on + off) return;
          counts.errors += on + off;
          if (on + off + fixed === added) {
            counts.clean++;
            if (!added) counts.kept++;
          }
        }
      }
      if (first && JSON.stringify(first) !== JSON.stringify(counts)) return;
      first = counts;
    }
    if (!selected && (method.oneStepX !== first.errors * item.seeds.length ||
        method.xErrors !== method.oneStepX)) return;
    return first;
  }
  function renderHistory(data, entries) {
    const panel = find('round-history');
    const rounds = data.round?.rounds;
    panel.hidden = !Array.isArray(rounds) || !rounds.length;
    if (panel.hidden) return;
    const table = panel.querySelector('table');
    table.replaceChildren();
    const head = table.createTHead().insertRow();
    for (const label of ['模型', ...rounds.map(n => typeof n === 'string' ? n : '第' + n + '轮'), '保持 / 原有']) {
      head.append(el('th', '', label));
    }
    const body = table.createTBody();
    for (const item of entries) {
      const tr = body.insertRow();
      tr.append(el('th', '', item.name));
      let latest;
      rounds.forEach((n, i) => {
        const ref = item.history?.[i];
        latest = historyCounts(data.search, ref, ref?.seeds ? { ...item, seeds: ref.seeds } : item);
        const td = tr.insertCell();
        if (!latest) {
          td.textContent = '待核';
          return;
        }
        const btn = el('button', grade(latest.errors), samples(latest.errors));
        btn.type = 'button';
        btn.setAttribute('aria-label', item.name + ' ' + (typeof n === 'string' ? n : '第' + n + '轮') + ' ' + latest.errors + ' 错，查看明细');
        btn.addEventListener('click', () => openMethod(ref));
        td.append(btn);
      });
      const td = tr.insertCell();
      td.textContent = latest ? latest.kept + ' / ' + latest.clean : '待核';
      if (latest && latest.kept !== latest.clean) td.className = 'failed';
    }
  }
  function renderResiduals(data, entries, complete) {
    const panel = find('residuals');
    const grid = find('residual-grid');
    grid.replaceChildren();
    panel.hidden = !complete;
    if (!complete) return;
    const lines = [];
    let count = 0;
    for (const item of entries) {
      const batch = data.search.series.find(b => b.id === item.batch);
      const method = batch.methods[item.method];
      let total = 0;
      const sums = [0, 0, 0, 0];
      for (const group of item.groups) {
        const indices = method.slices.map((v, i) => v.group === group && (item.seed == null || item.seed === v.seed) ? i : -1).filter(i => i >= 0);
        const first = method.slices[indices[0]].step;
        // A single view is only valid when the row counts agree for every seed.
        if (!indices.every(i => JSON.stringify(method.slices[i].step) === JSON.stringify(first))) {
          panel.hidden = true;
          return;
        }
        const row = el('div', 'residual-row');
        const label = item.name + ' · 工况 ' + group;
        row.append(el('span', '', label));
        let seen = false;
        first.forEach((values, channel) => {
          values.forEach((v, i) => sums[i] += v);
          const [on, off] = values;
          if (on + off === 0) return;
          total += on + off;
          count++;
          seen = true;
          const device = 'S' + (channel + 1);
          const btn = el('button', '', device + '　' + samples(on) + ' / ' + samples(off));
          btn.type = 'button';
          btn.setAttribute('aria-label', label + ' ' + device + ' 误导通 ' + on + ' 漏导通 ' + off);
          btn.addEventListener('click', () => openMethod(item, indices[0]));
          row.append(btn);
        });
        if (seen) lines.push(row);
      }
      if (total !== item.after || [item.falseOn, item.falseOff, item.fixed, item.regressed]
          .some((n, i) => sums[i] !== n)) {
        panel.hidden = true;
        return;
      }
    }
    panel.hidden = !count;
    panel.querySelector('summary').textContent = '定位剩余 X 错误 · ' + count + ' 个工况通道';
    grid.append(...lines);
  }
  function batchGrade(batch, method) {
    if (pairedCounts(batch, method, false) == null) return 'waiting';
    let worst = 0;
    for (const seed of batch.seeds ?? [null]) {
      for (const mode of ['step', 'feedback']) {
        let count = 0;
        for (const r of method.slices) {
          if (r.seed === seed) for (const [on, off] of r[mode]) count += on + off;
        }
        worst = Math.max(worst, count);
      }
    }
    return grade(worst);
  }
  function pairedCounts(batch, method, equalModes = true) {
    const groups = batch.groups;
    const seeds = batch.seeds ?? [null];
    if (!Array.isArray(seeds) || !seeds.length || new Set(seeds).size !== seeds.length) return;
    if (!Array.isArray(groups) || !groups.length || new Set(groups).size !== groups.length ||
        !validCount(batch.channels) || !batch.channels || !validCount(batch.labels) || !batch.labels ||
        method.total !== groups.length * seeds.length || method.runs !== method.total ||
        list(method.slices).length !== method.total) return;
    const sums = [0, 0];
    for (const seed of seeds) for (const group of groups) {
      const found = method.slices.filter(v => v.group === group && v.seed === seed);
      if (found.length !== 1) return;
      for (const [i, key] of ['step', 'feedback'].entries()) {
        const rows = found[0][key];
        if (!Array.isArray(rows) || rows.length !== batch.channels) return;
        for (const row of rows) {
          if (!Array.isArray(row) || row.length !== 4 || !row.every(validCount) ||
              row[0] + row[1] < row[3]) return;
          sums[i] += row[0] + row[1];
        }
      }
    }
    if (sums[0] === method.oneStepX && sums[1] === method.xErrors &&
        (!equalModes || sums[0] === sums[1]) && Math.max(...sums) <= batch.labels) return sums[0];
  }
  function measuredReplay(item, mode) {
    const rows = list(item.slices);
    if (!validCount(item.groups) || !item.groups || rows.length !== item.groups ||
        new Set(rows.map(v => v.label)).size !== item.groups ||
        !validCount(item.channels) || !item.channels || !validCount(item.labels) || !item.labels)
      return;
    let labels = 0;
    const sums = [0, 0, 0, 0];
    for (const slice of rows) {
      if (!validCount(slice.labels) || !slice.labels || !slice.label ||
          !Array.isArray(slice[mode]) || slice[mode].length !== item.channels) return;
      labels += slice.labels;
      for (const row of slice[mode]) {
        if (!Array.isArray(row) || row.length !== 4 || !row.every(validCount)) return;
        const [on, off, fixed, added] = row;
        if (on + off < added || (on + off + fixed) * item.channels > slice.labels) return;
        row.forEach((x, i) => { sums[i] += x; });
      }
    }
    if (labels !== item.labels || !validCount(item.before) ||
        sums[0] + sums[1] + sums[2] !== item.before + sums[3] ||
        !Array.isArray(item[mode]) || JSON.stringify(sums) !== JSON.stringify(item[mode])) return;
    return sums;
  }
  function renderStress(data) {
    const panel = find('stress');
    const scenarios = list(data.stress);
    panel.replaceChildren();
    const title = el('h3', '', '输入精度与扰动');
    const chooser = el('select');
    chooser.setAttribute('aria-label', '选择历史电气量的精度或扰动');
    scenarios.forEach((v, i) => chooser.add(new Option(v.name, i)));
    const header = el('div', 'stress-head');
    header.append(title, chooser);
    const region = el('div', 'stress-results');
    region.setAttribute('aria-live', 'polite');
    const note = el('p', '');
    const shortcuts = el('div', 'scenario-links');
    for (const [caption, term] of [['拟合组筛选', '拟合组筛选 · 原精度'], ['NPC 历史状态', 'NPC 历史状态与双向反演 · 半精度'],
                                   ['储能 VSC 跨相投影', '储能 VSC 跨相投影 · 半精度']]) {
      const id = scenarios.findIndex(s => s?.name?.includes(term));
      if (id < 0) continue;
      const button = el('button', '', caption);
      button.type = 'button';
      button.onclick = () => {
        chooser.selectedIndex = id;
        chooser.dispatchEvent(new Event('change'));
      };
      shortcuts.append(button);
    }
    panel.append(header, shortcuts, note, region);
    const update = () => {
      region.replaceChildren();
      const scenario = scenarios[chooser.selectedIndex];
      note.textContent = (scenario?.expected ? '' : '第 16 轮 → 第 17 轮。两轮使用相同的开发输入，每个种子分列。') +
        (scenario?.note || '修复和新增按同一工况、器件、采样点逐项比较。');
      const rows = list(scenarios[chooser.selectedIndex]?.cases);
      const expected = scenario?.expected;
      const names = new Set(rows.map(v => v.name));
      const count = expected == null ? 6 : (Array.isArray(expected) ? expected.length : 0);
      if (!count || rows.length !== count || names.size !== count ||
          (expected != null && (new Set(expected).size !== count || expected.some(name => !names.has(name))))) {
        region.append(el('strong', 'missing', '模型或种子缺测，待核'));
        return;
      }
      for (const item of rows) {
        const card = el('article', 'replay-card');
        card.append(el('h4', '', item.name));
        let valid = true;
        for (const [mode, label] of [['step', '单步'], ['feedback', '递推']]) {
          const before = item.prior?.[mode];
          const counts = measuredReplay({ ...item, before }, mode);
          if (!counts) {
            valid = false;
            break;
          }
          const [on, off, fixed, added] = counts;
          const line = el('div', 'replay-line', label);
          line.append(el('strong', grade(on + off), samples(before) + ' → ' + samples(on + off)));
          line.append(el('span', '', '修复 ' + samples(fixed) + '　新增 ' + samples(added)));
          card.append(line);
        }
        if (valid) addBreakdown(card, { ...item, paired: true });
        else card.replaceChildren(el('h4', '', item.name), el('strong', 'missing', '计数不完整，待核'));
        region.append(card);
      }
    };
    chooser.addEventListener('change', update);
    update();
  }


  function renderFrozen(data) {
    const panel = find('frozen');
    if (!panel) return;
    panel.hidden = true;
    panel.replaceChildren();
    const items = list(data.frozen);
    if (!items.length) return;
    panel.hidden = false;
    panel.append(el('h3', '', '冻结后复核 · 历史数据'));
    panel.append(el('p', '', '第 36 轮先列两套 NPC 端点复训模型与各自原模型的逐点比较。原精度、半精度和迁移分别判定。后续保留历轮记录。可用空格分隔多个关键词。重复使用的历史留出不能替代独立激励。'));
    const filter = el('input');
    filter.type = 'search';
    filter.placeholder = '筛选模型、精度或版本';
    const toolbar = el('label', 'frozen-filter', '查找记录');
    const count = el('span', '', items.length + ' 项');
    count.setAttribute('aria-live', 'polite');
    toolbar.append(filter, count);
    panel.append(toolbar);
    filter.oninput = () => {
      const terms = filter.value.trim().toLowerCase().split(/\s+/);
      let matches = 0;
      for (const card of panel.querySelectorAll('.replay-card')) {
        const title = card.querySelector('h4').textContent.toLowerCase();
        card.hidden = !terms.every(term => title.includes(term));
        if (!card.hidden) matches++;
      }
      count.textContent = matches + ' 项';
      panel.scrollTop = 0;
    };
    for (const item of items) {
      const card = el('article', 'replay-card');
      const before = mode => item.prior === undefined ? item.before : item.prior?.[mode];
      const step = measuredReplay({ ...item, before: before('step') }, 'step');
      const feedback = measuredReplay({ ...item, before: before('feedback') }, 'feedback');
      card.append(el('h4', '', item.name + ' · ' + samples(item.labels) + ' 个标签'));
      if (step && feedback) {
        for (const [mode, label, [on, off, fixed, added]] of [['step', '单步', step], ['feedback', '递推', feedback]]) {
          const line = el('div', 'replay-line', label);
          line.append(el('strong', grade(on + off), samples(before(mode)) + ' → ' + samples(on + off)));
          line.append(el('span', '', '修复 ' + samples(fixed) + '　新增 ' + samples(added)));
          card.append(line);
        }
        addBreakdown(card, { ...item, paired: true });
      } else {
        card.append(el('strong', 'missing', '计数不完整，待核'));
      }
      panel.append(card);
    }
  }

  function renderPilot(data) {
    const box = find('pilot');
    if (!box) return;
    box.hidden = true;
    box.replaceChildren();
    const batch = list(data.search?.series).find(b => b.id === data.pilot);
    const methods = list(batch?.methods);
    if (!methods.length || batch.done !== batch.total ||
        methods.reduce((n, m) => n + m.total, 0) !== batch.total) return;
    const counts = methods.map(m => pairedCounts(batch, m));
    if (counts.some(n => !validCount(n))) return;
    const title = el('p', '', '第 12 轮 · 储能 VSC 参数扰动');
    title.append(el('span', '', '开发集五折 · 单步与递推 X 错误'));
    box.append(title);
    for (const [method, n] of counts.entries()) {
      const button = el('button', '', methods[method].name + '　');
      button.type = 'button';
      button.append(el('b', n ? 'failed' : '', samples(n) + ' 错'));
      button.addEventListener('click', () => openMethod({ batch: batch.id, method }));
      box.append(button);
    }
    box.append(el('small', '', '此处保留第 12 轮完整训练轨迹标定的对照。第 15 轮开发组另测四次试算，h 下调或上调 0.1% 均错 15 次。'));
    box.hidden = false;
  }
  function renderRound(data) {
    renderStress(data);
    renderFrozen(data);
    renderPilot(data);
    const chooser = find('round-seed');
    chooser.parentElement.hidden = !data.round?.bySeed;
    chooser.onchange = () => renderSeed(data);
    renderSeed(data);
  }
  function renderSeed(data) {
    const group = data.round;
    const entries = list(group?.bySeed ? group.bySeed[find('round-seed').value] : group?.results);
    find('round').hidden = !group;
    if (!group) return;
    const labels = list(group.results).map(x => x.name);
    if (!entries.length || !labels.length || new Set(labels).size !== labels.length ||
        entries.length !== labels.length || entries.some((x, i) => x?.name !== labels[i]) ||
        (group.bySeed && Array.from(find('round-seed').options).some(o =>
          list(group.bySeed[o.value]).length !== labels.length))) {
      find('comparison').replaceChildren(el('span', 'missing', '模型或种子缺测，待核验。'));
      find('comparison-note').textContent = '';
      find('residuals').hidden = true;
      find('round-history').hidden = true;
      return;
    }
    find('round-label').textContent = group.title;
    find('comparison-note').textContent = group.note;
    let verified = true;
    const fragment = document.createDocumentFragment();
    for (const item of entries) {
      const node = el('button', 'compare-case');
      node.type = 'button';
      const title = el('span', 'compare-title', item.name);
      title.append(el('small', '', samples(item.labels) + ' 个标签'));
      node.append(title);
      const batch = list(data.search?.series).find(b => b.id === item.batch);
      const method = list(batch?.methods)[item.method];
      const repeats = batch?.labels / item.labels;
      const complete = historyCounts(data.search, item, item)?.errors === item.after
        && Number.isSafeInteger(repeats) && repeats > 0
        && validCount(method?.total) && method.total > 0 && method.runs === method.total
        && list(method.slices).length === method.total
        && (item.seed != null ? String(item.seed) === find('round-seed').value :
          method.oneStepX === repeats * item.after && method.xErrors === repeats * item.feedback)
        && [item.before, item.after, item.fixed, item.regressed, item.feedback,
                        item.falseOn, item.falseOff, item.labels].every(validCount)
        && item.labels > 0 && item.before <= item.labels && item.after <= item.labels
        && item.before - item.fixed + item.regressed === item.after
        && item.after === item.falseOn + item.falseOff
        && item.feedback === item.after;
      if (complete) {
        const total = el('span', 'compare-total', samples(item.before) + ' → ');
        total.append(el('strong', grade(item.after), samples(item.after)));
        total.append(el('small', grade(item.after), ' · ' + (item.after === 0 ? '零错' : item.after < 10 ? '容差内' : '超限')));
        const pair = el('span', 'compare-pair');
        pair.append('修复 ' + samples(item.fixed) + '　', el('b', item.regressed ? 'failed' : '', '新增 ' + samples(item.regressed)));
        node.append(total, pair, el('span', 'compare-split',
          '误导通 ' + samples(item.falseOn) + '　漏导通 ' + samples(item.falseOff)));
      } else {
        verified = false;
        node.append(el('span', 'missing', '请分回放方式查看'));
      }
      node.append(el('span', 'compare-link', '逐器件核对 →'));
      node.disabled = !method;
      node.addEventListener('click', () => openMethod(item));
      fragment.append(node);
    }
    find('comparison').replaceChildren(fragment);
    renderResiduals(data, entries, verified);
    renderHistory(data, entries);
  }
  function updateExperiments(data) {
    const order = find('phase-order');
    if (!order) return;
    const arm = find('phase-arm');
    const method = find('phase-method');
    const orders = ['012', '120', '201', '021', '102', '210'];
    if (!order.length) {
      for (const key of orders) order.add(new Option([...key].map(k => 'ABC'[k]).join(' → '), key));
      order.value = '120';
    }
    function card(name, value, lines, style = '') {
      const item = el('article');
      item.append(el('h3', '', name), el('strong', style, value));
      for (const line of lines) item.append(el('p', '', line));
      return item;
    }
    const drawPhase = () => {
      const grid = find('phase-grid');
      grid.replaceChildren();
      const rows = list(data.rotations).filter(r => r.order === order.value && r.swap === Number(arm.value));
      const r = rows[0];
      const note = find('phase-note');
      if (rows.length !== 1 || ![1, -1].includes(r.orientation) ||
          ![r.on, r.off, r.delta].every(validCount) || ![r.aligned, r.path].every(v => Array.isArray(v) && v.length === 2 && v.every(validCount)) ||
          ![r.fixed, r.added].every(validCount) || r.fixed > 17 || r.delta % 2 || r.on + r.off !== 17) {
        note.textContent = '变换数据缺测，待核';
        return;
      }
      const same = r.orientation === 1;
      if (method.value === 'aligned') {
        const x = 17 - r.fixed + r.added;
        grid.append(
          card('旋转生成元', same ? '保留 J' : '改用 −J', [same ? '无需修改系数' : '同步反转 8 个系数']),
          card('X 错误', samples(x) + (x ? '' : ' · 零错'), ['直接半精度 17 项'], grade(x)),
          card('修复 / 新增', r.fixed + ' / ' + r.added, ['对照为原相序直接半精度']),
          card('S 错误 · 单步 / 递推', r.aligned.join(' / '), ['与原相序复核结果一致'])
        );
        note.textContent = '按相序更新旋转生成元，再用同一套物理约束重建。12 种变换的三态输出映回原序后逐项一致。单独校正方向仍保留原有的 17 次漏导通。两种子分别验证，变换次数不计入样本量。';
        return;
      }
      grid.append(
        card('变换后的旋转方向', same ? '保持' : '反转', [same ? '原旋转模型适用' : '仍沿用原旋转模型'], same ? 'zero' : 'failed'),
        card('X 错误', samples(r.on + r.off) + ' · 超限', ['误导通 ' + r.on + '　漏导通 ' + r.off], 'failed'),
        card('相对原相序的修复 / 新增', r.delta / 2 + ' / ' + r.delta / 2, ['改变 ' + r.delta + ' 个导通判定']),
        card('S 错误 · 单步 / 递推', r.path.join(' / '), ['含导通和路径错误'])
      );
      note.textContent = (same ? '6 种同向变换都保留了原先的 17 次漏导通，投票无法纠正。' :
        '6 种反向变换都改变了错误位置。原有漏导通消失，却新增 17 项错误。反相序还需变换旋转模型。') +
        '上述 12 种变换均用直接半精度输入。交换门极、状态与三拍电气历史后将输出映回原序。种子 97、211 各自合并五折，结果相同。';
    };
    order.onchange = arm.onchange = method.onchange = drawPhase;
    drawPhase();
    const fields = [...find('families').querySelectorAll('select')];
    const mode = find('precision-mode');
    const presets = [...find('presets').querySelectorAll('button')];
    function drawLayout() {
      const id = fields.map(f => f.value).join(',');
      presets.forEach(b => b.setAttribute('aria-pressed', b.dataset.widths === id ? 'true' : 'false'));
      const rows = list(data.precision).filter(r => Array.isArray(r.widths) && r.widths.join(',') === id);
      const grid = find('layout-grid');
      const note = find('layout-note');
      grid.replaceChildren();
      const result = rows[0];
      const names = ['TNPC', 'NPC', 'ANPC', 'VSC'];
      if (rows.length !== 1 || typeof result.equal !== 'boolean' || list(result.metrics).length !== 4 ||
          !result.metrics.every((m, i) => m.name === names[i] && validCount(m.bytes) && validCount(m.raw) &&
            m.bytes > 0 && m.bytes <= m.raw && ['step', 'feedback'].every(k =>
              Array.isArray(m[k]) && m[k].length === 6 && m[k].every(validCount)))) {
        note.textContent = '方案计数不完整，待核';
        return;
      }
      note.textContent = result.equal
        ? '与原精度的三态预测逐项一致。全部开发外折及内置模型均通过两种回放的核验。'
        : '未通过全部开发核验。至少一项模型或外折的三态预测有变化。';
      for (const m of result.metrics) {
        const [on, off, fixed, added, s, diff] = m[mode.value];
        const x = on + off;
        const size = (100 * (1 - m.bytes / m.raw)).toFixed(1) + '%';
        grid.append(card(m.name === 'VSC' ? '储能 VSC' : m.name,
          'X ' + samples(x) + ' · ' + (x > 9 ? '超限' : x ? '容差内' : '零错'),
          ['误导通 ' + samples(on) + '　漏导通 ' + samples(off),
            '修复 ' + samples(fixed) + '　新增 ' + samples(added),
            'S 错 ' + samples(s) + '　变化 ' + samples(diff),
            m.raw + ' → ' + m.bytes + ' B　节省 ' + size], grade(x)));
      }
    }
    fields.forEach((field, j) => {
      if (!field.length) {
        for (const bits of [16, 32, 64]) field.add(new Option('FP' + bits, bits));
        field.value = presets[0].dataset.widths.split(',')[j];
      }
      field.onchange = drawLayout;
    });
    mode.onchange = drawLayout;
    for (const button of presets) button.onclick = () => {
      button.dataset.widths.split(',').forEach((v, i) => { fields[i].value = v; });
      drawLayout();
    };
    drawLayout();
  }


  function updateDuality(data) {
    const panel = find('duality');
    if (!panel) return;
    panel.hidden = true;
    const all = data.symmetries;
    const model = find('duality-model'), map = find('duality-map'), direction = find('duality-direction');
    const names = ['VSC', 'TNPC', 'NPC', 'ANPC', 'ANPC-41', 'ANPC-39', 'ANPC-26', 'NPC-890'];
    if (!names.every(n => list(all?.[n]?.variants).length)) return;
    const previous = model.value;
    model.replaceChildren(...names.map(n => new Option(n === 'VSC' ? '储能 VSC' : n, n)));
    if (names.includes(previous)) model.value = previous;
    function draw() {
      const c = all[model.value];
      const v = c.variants[Number(map.value)];
      const key = c.oriented ? direction.value : 'direct';
      const t = v[key], totals = c[key], base = c.baseline;
      const grid = find('duality-cards');
      grid.replaceChildren();
      find('duality-detail').textContent = '';
      const complete = t && totals && [c.labels, c.nonidentity, c.groups, totals.x_equal, totals.s_equal,
        base.x_errors, base.s_errors, t.x_diff, t.s_diff, t.x_errors, t.s_errors, t.false_on, t.false_off,
        t.fixed, t.regressed].every(validCount) && c.nonidentity === c.variants.length &&
        t.false_on + t.false_off === t.x_errors && base.x_errors - t.fixed + t.regressed === t.x_errors;
      if (!complete) {
        find('duality-context').textContent = '核验记录不完整，待复核。';
        return;
      }
      find('duality-context').textContent = c.groups + ' 个开发工况 · ' + samples(c.labels) +
        ' 个器件时刻　当前方式下，' + totals.x_equal + ' / ' + c.nonidentity + ' 种映射保持 X，' +
        totals.s_equal + ' / ' + c.nonidentity + ' 种保持 S。';
      const pair = (a,b) => samples(a) + ' → ' + samples(b);
      function item(title, number, note) {
        const card = el('article');
        card.append(el('h3', '', title), el('strong', '', number), el('p', '', note));
        grid.append(card);
      }
      item('导通预测变化', samples(t.x_diff), t.x_diff ? '与原模型的 X 不同' : '全部导通判定相同');
      item('三态预测变化', samples(t.s_diff), '仅路径改变 ' + samples(t.s_diff - t.x_diff) + ' 次');
      item('对标签 · X 错误', pair(base.x_errors,t.x_errors), '误导通 ' + samples(t.false_on) + '　漏导通 ' + samples(t.false_off));
      item('对标签 · S 错误', pair(base.s_errors,t.s_errors), '原模型 → 换位后');
      find('duality-detail').textContent = '本次换位修复 ' + samples(t.fixed) + ' 项 X，新增 ' +
        samples(t.regressed) + ' 项。' + (v.orientation === -1 ? '此映射反转相序方向，可切换旋转校正观察差异。' :
        v.orientation === 1 ? '此映射保持相序方向。' : '该模型没有三相旋转项。');
    }
    function choose(keep) {
      const c = all[model.value];
      const old = map.value;
      map.replaceChildren(...c.variants.map((v,i) => new Option(v.channels.join(' · ') +
        (v.orientation === -1 ? '　反转' : v.orientation === 1 ? '　保持' : ''), String(i))));
      const reverse = c.variants.findIndex(v => v.orientation === -1);
      map.selectedIndex = keep && old && c.variants[Number(old)] ? Number(old) : Math.max(0, reverse);
      find('orientation-control').hidden = !c.oriented;
      draw();
    }
    model.onchange = () => choose(false);
    map.onchange = direction.onchange = draw;
    choose(true);
    panel.hidden = false;
  }


  function setupIntervals(data, pair, support = false) {
    const prefix = support ? 's36-' : pair ? 'p35-' : 'g34-';
    const panel = find(support ? 'support36' : pair ? 'pair35' : 'guard34');
    if (!panel) return;
    const form = (pair ? ['seed', 'mode', 'width'] : ['case', 'seed', 'mode']).map(id => find(prefix + id));
    const list = find(prefix + 'list'), caption = find(prefix + 'caption');
    const defaults = pair ? ['原半精度', '原区间', '上拍状态与互斥', '上拍状态与门极稳定'] : ['原半精度', '直接回填中点', '完整区间', '半宽试验', '四分之一宽试验'];
    function draw() {
      list.replaceChildren();
      caption.textContent = '记录不完整，待核验。';
      const values = form.map(s => s.value);
      const [c, seed, mode, width] = pair ? ['NPC', ...values] : values;
      const names = support ? (c === 'VSC'
        ? ['原半精度', '按状态选择三相投影']
        : ['原半精度', '无门极支路中点', '双向中点', '历史状态与双向反演']) : defaults;
      const states = support ? data.support36?.[c]?.[seed] : pair ? data.pair35?.[seed] : data.guard34?.[c]?.[seed];
      if (!states) return;
      for (const id of ['one_step', 'feedback']) {
        const r = states[id];
        if (!Array.isArray(r) || r.length !== (pair ? 7 : names.length) ||
            r.some(a => !Array.isArray(a) || a.length !== 6 || !a.every(validCount))) return;
        const [a, b, fixed, added, n] = r[0];
        if (!n || fixed || added || n !== data.guardLabels?.[c] ||
            r.some(([on, off, ok, bad, labels, s]) => labels !== n || on + off > s || s > n ||
              ok > a + b || bad > n - a - b || on + off !== a + b - ok + bad)) return;
      }
      const source = states[mode];
      if (!source) return;
      const rows = pair ? (width === 'full' ? source.slice(0, 4) : [source[0], ...source.slice(4)]) : source;
      const max = Math.max(1, ...rows.map(([a, b]) => a + b));
      caption.textContent = '种子 ' + seed + ' · 合并全部开发外折及器件，共 ' + samples(rows[0][4]) + ' 项判断。修复和新增均相对原半精度。';
      rows.forEach(([on, off, fixed, added, n, s], i) => {
        const box = el('div', support ? 's36-line' : pair ? 'p35-line' : 'g34-line');
        const errors = on + off;
        const heading = el('div', 'g34-heading');
        const label = ['零错', '容差内', '超限'][errors === 0 ? 0 : errors < 10 ? 1 : 2];
        heading.append(el('span', '', names[i]), el('strong', grade(errors), errors + ' 项 · ' + label));
        const bar = el('div', 'g34-track');
        bar.setAttribute('aria-hidden', 'true');
        for (const [name, num] of [['false-on', on], ['false-off', off]]) {
          const part = el('span', name);
          part.style.width = 100 * num / max + '%';
          bar.append(part);
        }
        const details = el('div', 'g34-nums');
        for (const item of ['误导通 ' + on, '漏导通 ' + off, '修复 ' + fixed, '新增 ' + added, '三态错误 ' + samples(s)]) {
          details.append(el('span', '', item));
        }
        box.append(heading, bar, details);
        list.append(box);
      });
    }
    for (const select of form) select.onchange = draw;
    draw();
  }

  function setupDual33(data) {
    const panel = find('dual33');
    if (!panel) return;
    panel.hidden = !data.dual33;
    const model = find('dual33-model'), metric = find('dual33-metric');
    const bars = find('dual33-bars'), result = find('dual33-result');
    function draw() {
      const row = data.dual33?.[model.value];
      bars.replaceChildren();
      result.textContent = '记录不完整，待核验。';
      if (!row || row.rounds !== 60 || !validCount(row.wins) || row.wins > row.rounds ||
          !validCount(row.labels) || !row.labels) return;
      for (const key of ['ops', 'ns', 'X', 'S']) {
        const a = row[key];
        if (!Array.isArray(a) || a.length !== 3 ||
            !a.every(n => key === 'ns' ? Number.isFinite(n) && n > 0 : validCount(n))) return;
      }
      if (!row.ops.every(x => x > 0) || row.ops[0] <= row.ops[1] ||
          row.X[0] !== row.X[1] || row.S[0] !== row.S[1] ||
          row.X.some((x, j) => x > row.S[j] || row.S[j] > row.labels)) return;
      result.replaceChildren(el('strong', '', '减少 '+samples(row.ops[0]-row.ops[1])+' 个算子'));
      const speed = 100*(row.ns[1]/row.ns[0]-1);
      result.append(el('p', '', '对偶版中位耗时'+(speed <= 0 ? '减少 ' : '增加 ')+
        Math.abs(speed).toFixed(1)+'%，在 '+row.wins+' / 60 轮中更快。'));
      result.append(el('p', '', '开发记录共 '+samples(row.labels)+' 个器件判定，两个导出版本逐点一致。'));
      const values = row[metric.value], scale = Math.max(1, ...values);
      const unit = {ops: ' 个', ns: ' ns', X: ' 次', S: ' 次'}[metric.value];
      ['原共享版', '对偶版', '论文对照'].forEach((name, j) => {
        const title = el('div', '', name);
        const value = metric.value === 'ns' ? values[j].toFixed(2) : samples(values[j]);
        title.append(el('strong', '', value+unit));
        const track = el('div', 'dual-track'), bar = el('div');
        bar.style.width = (values[j]*100/scale)+'%';
        bar.style.background = ['#567394','#007566','#ae6530'][j];
        track.append(bar);
        bars.append(title, track);
      });
    }
    model.onchange = metric.onchange = draw;
    draw();
  }

  function setupContrasts(data) {
    const panel = find('roles32');
    if (!panel) return;
    panel.hidden = !data.roles32;
    const name = find('contrast-case'), metric = find('contrast-metric');
    const roles = find('contrast-roles'), bars = find('contrast-bars'), text = find('contrast-detail');
    function draw() {
      roles.replaceChildren();
      bars.replaceChildren();
      text.textContent = '记录不完整，待核验。';
      const row = data.roles32?.[name.value], ranks = data.ports31?.[name.value]?.ranks;
      if (!Array.isArray(ranks) || ranks.length !== 2 || !ranks.every(validCount)) return;
      const n = ranks[0]+ranks[1];
      if (!row || !validCount(n) || !n || !row.ac?.length || !row.dc?.length ||
          !Array.isArray(row.ac) || !Array.isArray(row.dc) ||
          !validCount(row.wins) || row.rounds !== 60 || row.wins > row.rounds) return;
      const ids = [...row.ac, ...row.dc];
      if (ids.length !== n || new Set(ids).size !== n ||
          !ids.every(j => validCount(j) && j >= 1 && j <= n)) return;
      for (const k of ['full', 'roles']) {
        const q = row[k];
        if (!q || !validCount(q.ops) || !q.ops || !Number.isFinite(q.ns) || q.ns <= 0 ||
            q.bits !== (k === 'roles' ? n : 6*n)) return;
      }
      for (const [group, law] of [[row.ac, '|U · iⱼ| > |I · vⱼ|'], [row.dc, '|U · I| > |vⱼ · iⱼ|']]) {
        roles.append(el('span', '', group.map(j => 'S'+j).join('  ·  ')), el('strong', '', law));
      }
      const values = [row.full[metric.value], row.roles[metric.value]];
      const unit = {ops: ' 个', ns: ' ns', bits: ' 位'}[metric.value];
      values.forEach((x, i) => {
        const title = el('div', '', i ? '按支路角色' : '完整比较族');
        title.append(el('strong', '', (metric.value === 'ns' ? x.toFixed(2) : samples(x)) + unit));
        const track = el('div', 'contrast-track'), bar = el('div');
        bar.style.width = (100*x/Math.max(...values))+'%';
        track.append(bar);
        bars.append(title, track);
      });
      const diff = (1-values[1]/values[0])*100;
      text.textContent = metric.selectedOptions[0].textContent + (diff >= 0 ? '减少 ' : '增加 ') +
        Math.abs(diff).toFixed(1) + '%。按角色比较在 ' + row.wins + ' / 60 轮中耗时更短。';
    }
    name.onchange = metric.onchange = draw;
    draw();
  }

  function setupPorts(data) {
    const panel = find('ports31');
    if (!panel) return;
    panel.hidden = !data.ports31;
    const controls = ['case', 'lag', 'format', 'vote'].map(k => find('law-' + k));
    const rank = find('law-rank'), lines = find('law-equations'), detail = find('law-detail');
    const band = find('law-band'), legend = find('law-legend');
    function draw() {
      const [name, lag, fmt, vote] = controls.map(v => v.value);
      const model = data.ports31?.[name], key = fmt + lag;
      rank.textContent = '';
      lines.replaceChildren();
      band.replaceChildren();
      legend.replaceChildren();
      detail.textContent = '记录不完整，待核验。';
      const full = model?.duals?.[key], weak = model?.ties?.[key];
      const reference = model?.[vote]?.['nominal' + lag];
      if (!model || !Array.isArray(model.ranks) || model.ranks.length !== 2 ||
          !model.ranks.every(validCount) || !model.equations?.length ||
          !validCount(model.items) || !model.items || ![full,weak,reference].every(r => r &&
              [r.pos,r.neg,r.abstain,r.reversed,r.mapped_errors,r.lost,r.gained].every(validCount) &&
              r.pos+r.neg+r.abstain === model.items && r.reversed <= r.pos+r.neg &&
              r.gained <= r.pos+r.neg && r.lost <= r.abstain) || weak.abstain > full.abstain) return;
      const row = vote === 'duals' ? full : weak;
      if (reference.abstain + row.lost !== row.abstain + row.gained) return;
      rank.textContent = '电压秩 ' + model.ranks[0] + '　电流秩 ' + model.ranks[1] + '　支路空间正交';
      for (const equation of model.equations) lines.append(el('strong', '', equation));
      for (const [label, count, color] of [['正向',row.pos,'#007566'],['反向',row.neg,'#2865ac'],['弃权',row.abstain,'#a6b8ca']]) {
        const part = el('span');
        part.style.width = (100*count/model.items)+'%';
        part.style.backgroundColor = color;
        band.append(part);
        const item = el('span', '', label+' ');
        item.append(el('strong', '', samples(count)));
        item.style.borderColor = color;
        legend.append(item);
      }
      const extra = full.abstain-weak.abstain;
      detail.textContent = samples(model.items)+' 个端口时刻。相对原精度方向翻转 '+samples(row.reversed)+
        ' 次，镜像或相序映射不符 '+samples(row.mapped_errors)+' 次。并列不投票比全票少弃权 '+samples(extra)+' 次。';
    }
    controls.forEach(control => control.onchange = draw);
    draw();
  }

  function setupLoop(data) {
    const panel = find('loop');
    if (!panel) return;
    const sets = find('loop-set'), mode = find('loop-mode'), fmt = find('loop-format');
    const cards = find('loop-cards'), visits = find('loop-visits'), note = find('loop-note');
    panel.hidden = !data.loop;
    function draw() {
      cards.replaceChildren();
      visits.replaceChildren();
      note.textContent = '记录不完整，待核验。';
      const row = data.loop?.[sets.value]?.[fmt.value + '_' + mode.value];
      if (!row || !Array.isArray(row.counts) || row.counts.length !== 4 ||
          ![...row.counts, row.labels, row.false_on, row.false_off, row.s_errors, row.s_diff,
            row.expanded, row.visits, row.fixed, row.regressed].every(validCount)) return;
      const steps = row.counts.reduce((a, v) => a + v, 0);
      if (!steps || row.labels !== steps * 6 || row.expanded !== steps * 4 - row.counts[0] * 3 ||
          row.visits !== row.counts.reduce((a, v, i) => a + v * (i+1), 0) ||
          row.false_on + row.false_off > row.s_errors || row.s_errors > row.labels ||
          row.s_diff > row.labels || row.fixed + row.regressed > row.s_diff) return;
      const errors = row.false_on + row.false_off;
      function card(name, num, desc, status) {
        const item = el('article');
        item.append(el('h3', '', name), el('strong', status, num), el('p', '', desc));
        cards.append(item);
      }
      card('原展开版试算', samples(row.expanded), '允许第一轮提前结束');
      card('循环版试算', samples(row.visits), '减少 ' + (100 * (1-row.visits/row.expanded)).toFixed(1) + '%');
      card('与旧版三态差异', samples(row.s_diff), samples(row.labels) + ' 个器件时刻');
      card('对标签 · X 错误', samples(errors) + (errors === 0 ? ' · 零错' : errors < 10 ? ' · 容差内' : ' · 超限'),
        '误导通 ' + samples(row.false_on) + '　漏导通 ' + samples(row.false_off), grade(errors));
      row.counts.forEach((n, i) => {
        const bar = el('div'), line = el('div', 'bar-row');
        const fill = el('i');
        fill.style.width = (100*n/steps) + '%';
        bar.append(fill);
        line.append(el('span', '', (i + 1) + ' 次'), bar, el('b', '', samples(n)));
        visits.append(line);
      });
      note.textContent = '种子 97 · ' + samples(steps) + ' 个采样步，各柱表示循环版执行对应试算次数的步数。对标签 S 错 ' +
        samples(row.s_errors) + ' 项。相对旧版 X 修复 ' + samples(row.fixed) + ' 项，新增 ' + samples(row.regressed) + ' 项。';
    }
    sets.onchange = mode.onchange = fmt.onchange = draw;
    draw();
  }


  function setupNpc(data) {
    const panel = find('npc30');
    if (!panel) return;
    panel.hidden = !data.npc30;
    if (panel.hidden) return;
    const ui = ['set', 'format', 'mode', 'control'].map(id => find('npc-' + id));
    const cards = find('npc-totals'), text = find('npc-detail');
    function draw() {
      cards.replaceChildren();
      text.textContent = '比较数据缺测，待核验。';
      const row = data.npc30.rows?.[ui.map(v => v.value).join('_')];
      const ref = data.npc30.speed?.[ui[3].value], trial = data.npc30.speed?.candidate;
      if (!row || ![ref, trial].every(v => validCount(v?.ops) && v.ops > 0 && Number.isFinite(v.ns) && v.ns > 0)) return;
      const { labels, baseline_false_on: priorOn, baseline_false_off: priorOff, false_on: on,
              false_off: off, fixed, regressed, s_prior: prevS, s_errors: nextS, s_diff: diff } = row;
      const prior = priorOn + priorOff, next = on + off;
      if (![labels, priorOn, priorOff, on, off, fixed, regressed, prevS, nextS, diff].every(validCount) ||
          labels === 0 || prior - fixed + regressed !== next || prior > prevS || next > nextS ||
          fixed > prior || regressed > next || prior + regressed > labels || fixed + regressed > diff ||
          Math.abs(prevS - nextS) > diff || Math.max(prevS, nextS, diff) > labels) return;
      const arrow = (a, b) => a + ' → ' + b;
      for (const [title, value, note] of [
        ['共享算子', arrow(samples(ref.ops), samples(trial.ops)), '对照 → NPC-890'],
        ['单步耗时 · ns', arrow(ref.ns.toFixed(2), trial.ns.toFixed(2)), '原精度开发录波'],
        ['X 错误', arrow(samples(prior), samples(next)), '修复 ' + samples(fixed) + '，新增 ' + samples(regressed)],
        ['S 错误', arrow(samples(prevS), samples(nextS)), '两模型有 ' + samples(diff) + ' 处输出不同']
      ]) {
        const item = el('article');
        const strong = el('strong', title === 'X 错误' ? grade(next) : '', value);
        item.append(el('h3', '', title), strong, el('p', '', note));
        cards.append(item);
      }
      text.textContent = '共 ' + samples(labels) + ' 个器件判定。NPC-890 误导通 ' + samples(on) +
        ' 次，漏导通 ' + samples(off) + ' 次，X ' + (next === 0 ? '零错' : next < 10 ? '在容差内' : '超限') + '。';
    }
    for (const picker of ui) picker.onchange = draw;
    draw();
  }

  function setupCycles(data) {
    const panel = find('cycles');
    if (!panel) return;
    panel.hidden = !data.cycles;
    const fmt = find('cycles-format'), mode = find('cycles-mode');
    const board = find('cycle-totals'), table = find('cycle-table'), note = find('cycle-detail');
    function draw() {
      board.replaceChildren();
      table.replaceChildren();
      note.textContent = '计数不完整，待核验。';
      const key = fmt.value + '_' + mode.value;
      const item = data.cycles?.[key], previous = data.loop?.development?.[key];
      const rows = list(item?.rows);
      if (!previous || !rows.length || ![item.full, item.period2, item.changedX, item.errors,
          item.errors_on_changing, item.errors_exit4].every(validCount) ||
          previous.counts?.[3] !== item.full || item.errors !== previous.false_on + previous.false_off ||
          rows.some(r => !/^[012]{4}$/.test(r.code) || ![r.count, r.false_on, r.false_off, r.s_errors].every(validCount)
            || r.false_on + r.false_off > r.s_errors || r.s_errors > r.count) ||
          new Set(rows.map(r => r.code)).size !== rows.length) return;
      const sum = get => rows.reduce((s, r) => s + get(r), 0);
      if (sum(r => r.count) !== item.full || sum(r => r.false_on + r.false_off) !== item.errors_on_changing ||
          item.errors_on_changing > item.errors_exit4 || item.errors_exit4 > item.errors ||
          sum(r => r.code.slice(0,2) === r.code.slice(2) ? r.count : 0) !== item.period2 ||
          sum(r => (r.code[0] === '0') !== (r.code[1] === '0') ? r.count : 0) !== item.changedX) return;
      for (const [label, value, text] of [
        ['算满四次', item.full, '采样步'],
        ['两种状态交替', item.period2, '整组状态重复'],
        ['通断发生变化', item.changedX, '第一次和第二次之间'],
        ['完整开发集 X 错误', item.errors, '包含提前退出步骤']
      ]) {
        const box = el('article');
        box.append(el('h3', '', label), el('strong', '', samples(value)), el('p', '', text));
        board.append(box);
      }
      for (const entry of [...rows].sort((a, b) => b.count - a.count)) {
        const line = el('tr');
        for (const code of entry.code) {
          const cell = el('td');
          cell.append(el('span', 'trial-state state-' + code, ['关断', '二极管', 'IGBT'][Number(code)]));
          line.append(cell);
        }
        const n = entry.false_on + entry.false_off;
        line.append(el('td', '', samples(entry.count)), el('td', n ? 'failed' : '', samples(n)));
        table.append(line);
      }
      const alternating = rows.find(r => r.code === '2020');
      if (alternating) {
        note.textContent = 'IGBT 与关断交替的 ' + samples(alternating.count) + ' 步中，最终漏导通 ' +
          samples(alternating.false_off) + ' 次。' + (fmt.value === 'fp16'
            ? '若一律改成导通，会把另外 ' + samples(alternating.count - alternating.false_off) + ' 次正确关断改错。'
            : '这些步骤的通断判断均正确。电流路径与通断状态需要分开判断。');
      }
    }
    fmt.onchange = mode.onchange = draw;
    draw();
  }


  function renderFits(data) {
    const pick = id => find('fit37-' + id);
    function update() {
      const method = pick('method').value, part = pick('part').value;
      const showRates = pick('metric').value === 'accuracy';
      const key = [part, pick('fmt').value, pick('mode').value].join('_');
      const cases = Object.keys(reference);
      const rows = cases.map(name => data.fit37?.[method]?.[key]?.[name]);
      const container = pick('rows');
      const caption = pick('caption');
      container.replaceChildren();
      const complete = rows.every((r, j) => Array.isArray(r) && r.length === 5
        && r.every(validCount) && r[0] > 0 && r[0] === data.fit37?.sizes?.[part]?.[cases[j]]
        && r[1] + r[2] <= r[3] && r[3] <= r[0] && r[4] > 0);
      if (!complete) {
        caption.textContent = '缺测或计数不完整，待核验。';
        return;
      }
      function accuracy(n, count) {
        const display = (100 * (n-count) / n).toFixed(6);
        return count && display === '100.000000' ? '<100%' : display + '%';
      }
      function line(title, [n, on, off, s, ops], sum) {
        const node = el('div', 'fit37-line');
        const name = el('strong', '', title);
        name.append(el('small', '', samples(n) + ' 次判断' + (sum ? '' : ' · ' + samples(ops) + ' 算子')));
        node.append(name);
        const x = on + off;
        const status = sum ? '各拓扑合计' : x === 0 ? '零错' : x < 10 ? '容差内' : '超限';
        for (const [kind, err, detail] of [['X', x, status], ['S', s, '仅路径错 ' + samples(s - x) + ' 次']]) {
          const value = el('span', '', kind + (showRates ? '  ' + accuracy(n, err) : ' 错 ' + samples(err) + ' 次'));
          value.append(el('small', '', detail));
          node.append(value);
        }
        node.append(el('span', '', '误导通 ' + samples(on) + '　漏导通 ' + samples(off)));
        container.append(node);
      }
      rows.forEach((r, i) => line(cases[i] === 'VSC' ? '储能 VSC' : cases[i], r, false));
      line('合计', rows.reduce((a, r) => a.map((v, i) => v + r[i]), [0,0,0,0,0]), true);
      const scope = part === 'holdout' ? '历史留出已重复使用，尚缺独立新激励。' : '在拟合数据上回放，不能代表新工况表现。';
      caption.textContent = scope + (showRates ? '合计准确率按判断数加权。' : '') +
        '每种拓扑分别判定 X，1–9 次在容差内，10 次起超限。算子按共享图计算。' +
        (method === 'paper' ? '论文规则采用同接口重写。' : '') + '递推仍使用录波电气量。';
    }
    for (const id of ['method','part','mode','fmt','metric']) pick(id).onchange = update;
    update();
  }

  function renderOverlap(data) {
    const mode = find('audit38-mode');
    const control = find('audit38-ref');
    const area = find('audit38-list');
    const note = find('audit38-summary');
    function update() {
      area.replaceChildren();
      note.textContent = '对照或拟合结果缺测，待核验。';
      const key = 'holdout_nominal_' + mode.value;
      let both = 0, added = 0, missed = 0, total = 0;
      const cards = [];
      for (const c of Object.keys(reference)) {
        const manual = c === 'TNPC' && control.value === 'manual';
        const record = data.tnpcManual38?.[mode.value];
        const pair = manual ? record?.shared : data.audit38?.[mode.value]?.[c];
        const a = manual ? record?.counts : data.fit37?.paper?.[key]?.[c];
        const b = data.fit37?.ports?.[key]?.[c];
        const n = data.fit37?.sizes?.holdout?.[c];
        if (!Array.isArray(pair) || pair.length !== 2 || !pair.every(validCount) ||
            ![a,b].every(r => Array.isArray(r) && r.length === 5 && r.every(validCount) &&
              r[0] === n && n > 0 && r[1]+r[2] <= r[3] && r[3] <= n &&
              r[1] >= pair[0] && r[2] >= pair[1])) return;
        const common = pair[0]+pair[1], trial = b[1]+b[2], baseline = a[1]+a[2];
        if (trial+baseline-common > n) return;
        const card = el('div', 'audit38-case');
        card.append(el('strong', '', c === 'VSC' ? '储能 VSC' : c));
        for (const [label, count] of [['端口拟合错', trial], ['对照错', baseline],
             ['共同误导通', pair[0]], ['共同漏导通', pair[1]], ['仅端口拟合错', trial-common]]) {
          const line = el('span', label === '仅端口拟合错' && count ? 'added' : '', label);
          line.append(el('b', '', samples(count) + ' 次'));
          card.append(line);
        }
        cards.push(card);
        both += common;
        added += trial-common;
        missed += baseline-common;
        total += n;
      }
      area.append(...cards);
      note.textContent = samples(total) + ' 次判断中，端口拟合错 ' + samples(both+added) + ' 次。双方都错 ' +
        samples(both) + ' 次，仅端口拟合错 ' + samples(added) + ' 次，仅对照错 ' + samples(missed) + ' 次。';
    }
    mode.onchange = control.onchange = update;
    update();
  }

  function renderBus(data) {
    const part = find('bus39-part'), mode = find('bus39-mode'), fmt = find('bus39-fmt');
    const control = find('bus39-ref'), area = find('bus39-list');
    const summary = find('bus39-summary'), note = find('bus39-note');
    function update() {
      area.replaceChildren();
      summary.textContent = '计数缺测或无法核对，待核验。';
      const cv = part.value === 'cv', transfer = part.value === 'transfer';
      control.disabled = cv;
      if (cv) control.value = 'base';
      note.textContent = transfer ? '仅核验了 NPC 改为 5 μs 和储能 VSC 更换门极序列。TNPC 与 ANPC 缺测。'
        : cv ? '合并同一种子的全部外折。论文评分复现未参与外折训练。'
        : control.value === 'paper' ? 'TNPC 对照为带拟合阈值的 GateTreeV2，其余采用手工同步规则。'
        : '误导通与漏导通按器件计次。每个拓扑分别判定，1 至 9 次为容差内。';
      const key = [part.value, fmt.value, mode.value, control.value].join('_');
      const cards = [];
      let total = 0, fp = 0, fn = 0, state = 0, fixed = 0, added = 0;
      for (const c of transfer ? ['NPC', 'VSC'] : Object.keys(reference)) {
        const row = data.bus39?.[key]?.[c];
        if (!Array.isArray(row) || row.length !== 7 || !row.every(validCount)) return;
        const [n, on, off, s, prior, fix, reg] = row, x = on + off;
        const expected = transfer ? (c === 'NPC' ? 719982 : 899910)
          : data.fit37?.sizes?.[cv ? 'development' : part.value]?.[c];
        if (n !== expected || n === 0 || x > s || s > n || prior + reg > n ||
            fix > prior || prior - fix + reg !== x) return;
        const card = el('div', 'bus39-case');
        const title = c === 'VSC' ? '储能 VSC' : c;
        card.append(el('strong', '', title + ' · ' + (x === 0 ? '零错' : x < 10 ? '容差内' : '超限')));
        const line = (label, value, warn = false) => {
          const item = el('span', warn ? 'added' : '', label);
          item.append(el('b', '', value));
          card.append(item);
        };
        line('器件判断', samples(n));
        line('对照 X → 本轮 X', samples(prior) + ' → ' + samples(x), x >= 10);
        line('误导通 / 漏导通', samples(on) + ' / ' + samples(off));
        line('修复 / 新增', samples(fix) + ' / ' + samples(reg), reg > 0);
        line('本轮 S', samples(s));
        cards.push(card);
        total += n;
        fp += on;
        fn += off;
        state += s;
        fixed += fix;
        added += reg;
      }
      area.append(...cards);
      summary.textContent = samples(total) + ' 次判断中，X 错 ' + samples(fp+fn) + ' 次（误导通 ' +
        samples(fp) + '，漏导通 ' + samples(fn) + '），S 错 ' + samples(state) +
        ' 次。相对对照修复 X ' + samples(fixed) + ' 次，新增 ' + samples(added) + ' 次。';
    }
    part.onchange = mode.onchange = fmt.onchange = control.onchange = update;
    update();
  }

  function renderSeries(data, id) {
    const pick = name => find(id + '-' + name);
    const complement = id === 'complement42';
    const slew = id === 'slew41';
    const part = pick('part'), ref = pick('ref'), mode = pick('mode'), fmt = pick('fmt');
    const area = pick('list'), summary = pick('summary');
    function update() {
      area.replaceChildren();
      summary.textContent = '计数缺测或无法配对，待核验。';
      const cv = part.value === 'cv';
      ref.disabled = !slew && cv;
      ref.querySelector('option[value="paper"]').disabled = cv;
      if (cv && (ref.disabled || ref.value === 'paper')) ref.value = complement ? 'slew' : slew ? 'dual' : 'base';
      const transfer = part.value === 'transfer';
      const names = transfer ? ['NPC', 'VSC'] : Object.keys(reference);
      pick('note').textContent = transfer ? 'NPC 改为 5 μs，储能 VSC 更换门极序列。另两种拓扑缺测。'
        : cv && complement ? '开发数据整组交叉验证。ANPC 三个种子的原精度 S 均从 33 次降至 2 次。储能 VSC 沿用上轮模型。'
        : cv ? '交叉验证属于开发实验。不同种子分列在 CSV 中。其余拓扑没有满足条件的器件对，保留原表达式。'
        : ref.value === 'paper' ? 'TNPC 的论文评分复现为 GateTreeV2。其他拓扑采用本地手工同步规则。'
        : '判定 X 时逐拓扑检查完整回放，1 至 9 次为容差内。独立激励和闭环验证仍待完成。';
      const key = [part.value, fmt.value, mode.value, ref.value].join('_');
      const cards = [];
      let n = 0, total = 0, counts = 0, repaired = 0, newErrors = 0;
      for (const name of names) {
        const row = data[id]?.[key]?.[name];
        const prior = data.bus39?.[[part.value, fmt.value, mode.value, 'base'].join('_')]?.[name];
        const last = complement ? data.slew41?.[[part.value, fmt.value, mode.value, 'dual'].join('_')]?.[name]
          : data.series40?.[[part.value, fmt.value, mode.value, 'base'].join('_')]?.[name];
        if (!Array.isArray(prior) || prior.length !== 7 || !prior.every(validCount) ||
            !Array.isArray(row) || row.length !== 11 || !row.every(validCount)) return;
        const [size, on, off, x0, fix, reg, s0, s, sf, sa, changes] = row;
        const x = on + off;
        if (!size || size !== prior[0] || s0 > size || x0 > s0 || x > s || s > size ||
            fix > x0 || sf > s0 || x0 + reg > size || s0 + sa > size ||
            x0 - fix + reg !== x || s0 - sf + sa !== s || changes < sf + sa || changes > size ||
            (ref.value === 'base' && (x0 !== prior[1] + prior[2] || s0 !== prior[3]))) return;
        if ((ref.value === 'dual' || ref.value === 'slew') && (!Array.isArray(last) || last.length !== 11 ||
            !last.every(validCount) || last[0] !== size || last[1] + last[2] !== x0 || last[7] !== s0)) return;
        const card = el('div', 'series40-row');
        const col = (label, value) => {
          const item = el('div');
          item.append(el('small', '', label), el('strong', '', value));
          card.append(item);
        };
        col(samples(size) + ' 次判断', name === 'VSC' ? '储能 VSC' : name);
        col('本轮 X · ' + (x === 0 ? '零错' : x < 10 ? '容差内' : '超限'), samples(x));
        col('误导通 / 漏导通', samples(on) + ' / ' + samples(off));
        col('对照 S → 本轮 S', samples(s0) + ' → ' + samples(s));
        col('S 修复 / 新增', samples(sf) + ' / ' + samples(sa));
        cards.push(card);
        n += size;
        counts += x;
        total += s;
        repaired += sf;
        newErrors += sa;
      }
      area.append(...cards);
      summary.textContent = samples(n) + ' 次器件判断，X 错 ' + samples(counts) + ' 次，S 错 ' +
        samples(total) + ' 次。与所选对照逐点比较，S 修复 ' + samples(repaired) + ' 次，新增 ' +
        samples(newErrors) + ' 次。';
    }
    part.onchange = ref.onchange = mode.onchange = fmt.onchange = update;
    update();
  }

  function render(data) {
    renderSeries(data, 'complement42');
    renderSeries(data, 'slew41');
    renderSeries(data, 'series40');
    renderBus(data);
    renderOverlap(data);
    renderFits(data);
    setupIntervals(data, false, true);
    setupIntervals(data, true);
    setupIntervals(data, false);
    setupDual33(data);
    setupContrasts(data);
    setupPorts(data);
    setupNpc(data);
    setupCycles(data);
    setupLoop(data);
    updateDuality(data);
    updateExperiments(data);
    const repo = find('repo');
    if (/^https:\/\/github\.com\/[\w.-]+\/[\w.-]+\/?$/i.test(data.repo)) {
      repo.href = data.repo;
      repo.hidden = false;
    } else {
      repo.hidden = true;
    }
    find('summary').textContent = data.summary || defaultSummary;
    find('updated').textContent = date(data.updated);
    renderSearch(data.search);
    renderRound(data);
    renderModels(data);
    const steps = list(data.steps);
    find('completed').textContent = steps.length
      ? steps.filter(item => item.state === 'done').length + ' / ' + steps.length + ' 项已完成' : '';
    renderWork('steps', steps);
    renderWork('servers', list(data.servers));
    const fragment = document.createDocumentFragment();
    const events = list(data.events).sort((a, b) => Date.parse(b.time) - Date.parse(a.time));
    for (const event of events) {
      const li = el('li');
      li.append(el('time', '', date(event.time)), el('p', '', event.text));
      fragment.append(li);
    }
    if (!events.length) fragment.append(el('li', 'empty', '暂无记录'));
    find('events').replaceChildren(fragment);
  }
  for (const button of document.querySelectorAll('[data-view]')) {
    button.addEventListener('click', () => {
      view = button.dataset.view;
      for (const b of button.parentElement.children) b.setAttribute('aria-pressed', String(b === button));
      renderModels(snapshot || {});
    });
  }

  // Classic scripts work on file:// without a local web server. Keep the last
  // verified snapshot on transient read errors while the data file is replaced.
  find('batch').addEventListener('change', () => renderSearch(snapshot?.search));
  const refresh = find('refresh');
  function reload(manual = false) {
    if (refresh.disabled) return;
    refresh.disabled = true;
    const script = el('script');
    const notice = find('notice');
    const release = () => {
      script.remove();
      refresh.disabled = false;
    };
    const fail = () => {
      notice.textContent = snapshot ? '读取更新失败，保留上次进度。'
        : '暂时无法读取进度文件，当前仅展示论文报告值。';
      notice.className = 'warning';
      release();
    };
    window.PORTSWITCH_STATUS = undefined;
    script.src = 'status.js?t=' + Date.now();
    script.onerror = fail;
    script.onload = () => {
      const data = window.PORTSWITCH_STATUS;
      if (!data || typeof data !== 'object' || Array.isArray(data)) return fail();
      const next = JSON.stringify(data);
      const changed = next !== lastData;
      if (changed) {
        render(data);
        snapshot = data;
        lastData = next;
      }
      notice.textContent = manual ? (changed ? '已读取新进度。' : '已检查，进度文件无变化。') : '';
      notice.className = '';
      if (manual) window.setTimeout(() => {
        if (!notice.className) notice.textContent = '';
      }, 3500);
      release();
    };
    document.head.append(script);
  }
  // Display the two frozen signed comparisons. Both present gates are enabled.
  function mirrorDemo() {
    const port = find('port-current');
    if (!port) return;
    const pair = find('pair-select');
    const cuts = [-6.695183128950894e-05, -0.00016388707835791405];
    const low = 0.00022096205499101, high = 0.007984711353990443;
    const format = v => (v * 1e6).toFixed(3) + ' × 10⁻⁶';
    const draw = () => {
      const band = pair.value === 'band';
      const current = port.valueAsNumber / 1e6;
      const threshold = cuts[Number(find('past-gate').value)];
      find('current-text').textContent = current === 0 ? '0' : format(current);
      find('criterion').textContent = band ? '二极管开区间' : '共享阈值 θ';
      find('common-cut').textContent = band ?
        '(' + (low * 1e6).toFixed(3) + ', ' + (high * 1e6).toFixed(3) + ') × 10⁻⁶' : format(threshold);
      find('role-left').textContent = band ? 'S5　+I' : 'S2　+I > θ';
      find('role-right').textContent = band ? 'S6　−I' : 'S3　−I > θ';
      for (const [id, signal] of [['path-left', current], ['path-right', -current]]) {
        const node = find(id);
        const diode = band ? signal > low && signal < high : signal <= threshold;
        node.textContent = diode ? '1 · 二极管' : '2 · IGBT';
        node.classList.toggle('diode', diode);
      }
    };
    pair.addEventListener('change', () => {
      const band = pair.value === 'band';
      find('gate-control').hidden = band;
      port.min = band ? -10000 : -250;
      port.max = band ? 10000 : 250;
      port.value = band ? 3000 : -100;
      draw();
    });
    port.addEventListener('input', draw);
    find('past-gate').addEventListener('change', draw);
    find('invert-current').addEventListener('click', () => {
      port.valueAsNumber = -port.valueAsNumber;
      draw();
    });
    draw();
  }
  function changeMeasure() {
    const key = find('measure').value;
    for (const group of document.querySelectorAll('.bench-grid article')) {
      const rows = [...group.querySelectorAll('.bar-result')];
      const values = rows.map(row => Number(row.dataset[key].replaceAll(',', '')));
      const max = Math.max(...values);
      rows.forEach((row, i) => {
        row.textContent = row.dataset[key];
        row.previousElementSibling.querySelector('i').style.width = (100 * values[i] / max) + '%';
      });
    }
    find('measure-note').textContent = key === 'time'
      ? '每个拓扑内独立缩放，越短越快。每步输出全部器件，包含完整输入检查。60 轮取中位数，不含网络求解。'
      : '每个拓扑内独立缩放，按静态表达式计数。循环体及共用子表达式只计一次。输入、常数与对偶引用不计作算子。';
  }
  if (find('measure')) {
    find('measure').addEventListener('change', changeMeasure);
    changeMeasure();
  }
  mirrorDemo();
  render({});
  refresh.addEventListener('click', () => reload(true));
  document.addEventListener('visibilitychange', () => { if (!document.hidden) reload(); });
  window.setInterval(() => { if (!document.hidden) reload(); }, 60000);
  reload();
})();
