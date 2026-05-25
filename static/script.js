const API_BASE = '';

async function apiCall(method, path, body) {
    const opts = {
        method,
        headers: { 'Content-Type': 'application/json' },
    };
    if (body !== undefined) opts.body = JSON.stringify(body);
    const res = await fetch(`${API_BASE}${path}`, opts);
    if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: res.statusText }));
        throw new Error(err.detail || err.message || `HTTP ${res.status}`);
    }
    return res.json();
}

function show(el) {
    if (typeof el === 'string') el = document.getElementById(el);
    el.classList.remove('hidden');
}

function hide(el) {
    if (typeof el === 'string') el = document.getElementById(el);
    el.classList.add('hidden');
}

function html(tag, attrs = {}, children = '') {
    const el = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
        if (k === 'class') el.className = v;
        else if (k === 'style') el.style.cssText = v;
        else el.setAttribute(k, v);
    }
    if (typeof children === 'string') el.innerHTML = children;
    else if (children instanceof HTMLElement) el.appendChild(children);
    else if (Array.isArray(children)) children.forEach(c => el.appendChild(c));
    return el;
}

function tableFromObj(obj) {
    const entries = Object.entries(obj);
    const rows = entries.map(([k, v]) =>
        `<tr><td><strong>${k}</strong></td><td>${formatValue(v)}</td></tr>`
    ).join('');
    return `<table><thead><tr><th>Ключ</th><th>Значение</th></tr></thead><tbody>${rows}</tbody></table>`;
}

function tableFromArray(arr, labelKey = 'key', valueKey = 'value') {
    const rows = arr.map(item =>
        `<tr>${Object.values(item).map(v => `<td>${formatValue(v)}</td>`).join('')}</tr>`
    ).join('');
    const headers = Object.keys(arr[0] || {}).map(h => `<th>${h}</th>`).join('');
    return `<table><thead><tr>${headers}</tr></thead><tbody>${rows}</tbody></table>`;
}

function formatValue(v) {
    if (v === null || v === undefined) return '<span class="badge badge-warning">нет</span>';
    if (typeof v === 'boolean') return v ? '<span class="badge badge-success">да</span>' : '<span class="badge badge-danger">нет</span>';
    if (typeof v === 'object') return `<pre>${JSON.stringify(v, null, 2)}</pre>`;
    return String(v);
}

function badge(status) {
    const map = {
        'healthy': 'badge-success', 'Trained': 'badge-success',
        'Loaded': 'badge-success', 'succes': 'badge-success',
        'true': 'badge-success', true: 'badge-success',
        'false': 'badge-danger', false: 'badge-danger',
        'Not Loaded': 'badge-warning',
    };
    const cls = map[status] || 'badge-info';

    // Перевод статусов на русский
    const labels = {
        'healthy': 'Исправен', 'Trained': 'Обучена', 'Loaded': 'Загружена',
        'succes': 'Успешно', 'Not Loaded': 'Не загружена',
        true: 'Да', false: 'Нет',
        'churn': '🔴 Отток', 'no_churn': '🟢 Удержан',
    };
    const label = labels[status] || status;
    return `<span class="badge ${cls}">${label}</span>`;
}

// ========== Health ==========
async function loadHealth() {
    const el = document.getElementById('health-content');
    try {
        const data = await apiCall('GET', '/health');
        el.innerHTML = `
            <div class="health-grid">
                <div class="health-item"><h4>Статус</h4><div class="value">${badge(data.status)}</div></div>
                <div class="health-item"><h4>Модель загружена</h4><div class="value">${badge(data.model_loaded)}</div></div>
                <div class="health-item"><h4>Датасет найден</h4><div class="value">${badge(data.dataset_present)}</div></div>
                <div class="health-item"><h4>Работает</h4><div class="value">${data.uptime}</div></div>
            </div>
        `;
    } catch (e) {
        el.innerHTML = `<div class="error">Ошибка загрузки статуса: ${e.message}</div>`;
    }
}

// ========== Dataset Info ==========
async function loadDatasetInfo() {
    const el = document.getElementById('dataset-info');
    try {
        const data = await apiCall('GET', '/dataset/info');
        let html = `<p><strong>Строк:</strong> ${data.rows_count} | <strong>Колонок:</strong> ${data.columns_count}</p>`;
        html += `<p><strong>Распределение churn:</strong> ${JSON.stringify(data.churn_dist)}</p>`;
        html += `<p><strong>Числовые признаки:</strong> ${data.numeric.join(', ')}</p>`;
        html += `<p><strong>Категориальные признаки:</strong> ${data.categorial.join(', ')}</p>`;
        html += `<h4>Превью (первые 5 строк):</h4><div class="table-wrap">${tableFromArray(data.x)}</div>`;
        el.innerHTML = html;
    } catch (e) {
        el.innerHTML = `<div class="error">Ошибка загрузки датасета: ${e.message}</div>`;
    }
}

async function loadDatasetSplit() {
    const el = document.getElementById('dataset-split');
    show(el);
    el.innerHTML = '<div class="loader">Загрузка разбиения...</div>';
    try {
        const data = await apiCall('GET', '/dataset/split-info');
        el.innerHTML = `
            <p><strong>X_train размер:</strong> ${data.X_train[0]} × ${data.X_train[1]}</p>
            <p><strong>X_test размер:</strong> ${data.X_test[0]} × ${data.X_test[1]}</p>
            <p><strong>y_train распределение:</strong> ${JSON.stringify(data.y_train)}</p>
            <p><strong>y_test распределение:</strong> ${JSON.stringify(data.y_test)}</p>
            <p><strong>y распределение:</strong> ${JSON.stringify(data.y)}</p>
            <p><strong>Числовые признаки:</strong> ${data.num_features.join(', ')}</p>
            <p><strong>Категориальные признаки:</strong> ${data.cat_features.join(', ')}</p>
        `;
    } catch (e) {
        el.innerHTML = `<div class="error">${e.message}</div>`;
    }
}

// ========== Train ==========
document.getElementById('train-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const form = e.target;
    const resultEl = document.getElementById('train-result');
    show(resultEl);
    resultEl.innerHTML = '<div class="loader">Обучение... (это может занять некоторое время)</div>';

    let hyperparams;
    try {
        hyperparams = JSON.parse(form.hyperparameters.value);
    } catch {
        resultEl.innerHTML = '<div class="error">Неверный JSON в гиперпараметрах</div>';
        return;
    }

    try {
        const data = await apiCall('POST', '/model/train', {
            model_type: form.model_type.value,
            hyperparameters: hyperparams,
        });
        resultEl.innerHTML = `
            <div class="success">✅ Модель успешно обучена!</div>
            <p><strong>ID:</strong> ${data.id}</p>
            <p><strong>Статус:</strong> ${badge(data.status)}</p>
            <h4>Метрики:</h4>
            ${tableFromObj(data.metrics)}
        `;
        loadStatus();
        loadHistory();
    } catch (e) {
        resultEl.innerHTML = `<div class="error">Ошибка обучения: ${e.message}</div>`;
    }
});

// ========== Model Status ==========
async function loadStatus() {
    const el = document.getElementById('status-content');
    try {
        const data = await apiCall('GET', '/model/status');
        if (data.status === 'Not Loaded') {
            el.innerHTML = `<span class="badge badge-warning">Не загружена: ${data.message}</span>`;
            return;
        }
        el.innerHTML = `
            <p><strong>Статус:</strong> ${badge(data.status)}</p>
            <p><strong>Тип модели:</strong> ${data.model_type}</p>
            <p><strong>Последнее обучение:</strong> ${data.last_train_time || 'Н/Д'}</p>
            <h4>Гиперпараметры:</h4>
            ${tableFromObj(data.hyperparameters)}
            <h4>Метрики:</h4>
            ${tableFromObj(data.metrics)}
        `;
    } catch (e) {
        el.innerHTML = `<div class="error">Ошибка загрузки статуса: ${e.message}</div>`;
    }
}

// ========== History ==========
async function loadHistory() {
    const el = document.getElementById('history-content');
    try {
        const data = await apiCall('GET', '/model/metrics');
        if (data.message) {
            el.innerHTML = `<p>${data.message}</p>`;
            return;
        }
        const rows = data.history.map(r => `
            <tr>
                <td>${r.id}</td>
                <td>${r.model_name}</td>
                <td>${r.model_type}</td>
                <td>${r.metrics ? r.metrics.accuracy ?? '-' : '-'}</td>
                <td>${r.metrics ? r.metrics['f1-score'] ?? '-' : '-'}</td>
                <td>${r.timestamp ? new Date(r.timestamp).toLocaleString() : '-'}</td>
                <td>${badge(r.status)}</td>
            </tr>
        `).join('');
        el.innerHTML = `
            <p><strong>Всего:</strong> ${data.count} | <strong>Последний ID:</strong> ${data.last_train?.id || '-'}</p>
            <div class="history-scroll">
            <table>
                <thead><tr><th>ID</th><th>Имя</th><th>Тип</th><th>Accuracy</th><th>F1-Score</th><th>Дата</th><th>Статус</th></tr></thead>
                <tbody>${rows}</tbody>
            </table>
            </div>
        `;
    } catch (e) {
        el.innerHTML = `<div class="error">Ошибка загрузки истории: ${e.message}</div>`;
    }
}

// ========== Schema ==========
async function loadSchema() {
    const el = document.getElementById('schema-content');
    try {
        const data = await apiCall('GET', '/model/schema');
        el.innerHTML = tableFromObj(data);
    } catch (e) {
        el.innerHTML = `<div class="error">Ошибка загрузки схемы: ${e.message}</div>`;
    }
}

// ========== Single Predict ==========
document.getElementById('predict-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const form = e.target;
    const resultEl = document.getElementById('predict-result');
    show(resultEl);
    resultEl.innerHTML = '<div class="loader">Предсказание...</div>';

    const features = {};
    const inputs = form.querySelectorAll('input, select');
    inputs.forEach(inp => {
        let val = inp.value;
        if (inp.type === 'number') val = parseFloat(val);
        features[inp.name] = val;
    });

    try {
        const data = await apiCall('POST', '/predict', [features]);
        renderPredictResult(resultEl, data);
    } catch (e) {
        resultEl.innerHTML = `<div class="error">Ошибка предсказания: ${e.message}</div>`;
    }
});

// ========== Batch Predict ==========
document.getElementById('batch-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const form = e.target;
    const resultEl = document.getElementById('batch-result');
    show(resultEl);
    resultEl.innerHTML = '<div class="loader">Пакетный расчёт...</div>';

    let batch;
    try {
        batch = JSON.parse(form.batch.value);
        if (!Array.isArray(batch)) throw new Error('Must be an array');
    } catch {
        resultEl.innerHTML = '<div class="error">Неверный JSON-массив в пакетном вводе</div>';
        return;
    }

    try {
        const data = await apiCall('POST', '/predict', batch);
        renderPredictResult(resultEl, data);
    } catch (e) {
        resultEl.innerHTML = `<div class="error">Ошибка пакетного расчёта: ${e.message}</div>`;
    }
});

function renderPredictResult(el, data) {
    if (!data.results || data.results.length === 0) {
        el.innerHTML = '<p>Нет результатов</p>';
        return;
    }
    const rows = data.results.map((r, i) => `
        <tr>
            <td>#${i + 1}</td>
            <td>${badge(r.prediction === 1 ? 'churn' : 'no_churn')}</td>
            <td>${r.prediction}</td>
            <td>${r.probabilities ? `${(parseFloat(r.probabilities['1']) * 100).toFixed(1)}%` : '-'}</td>
            <td>${r.probabilities ? `${(parseFloat(r.probabilities['0']) * 100).toFixed(1)}%` : '-'}</td>
        </tr>
    `).join('');
    el.innerHTML = `
        <div class="success">✅ Предсказание выполнено</div>
        <table>
            <thead><tr><th>#</th><th>Вердикт</th><th>Прогноз</th><th>Вероятность оттока</th><th>Вероятность удержания</th></tr></thead>
            <tbody>${rows}</tbody>
        </table>
    `;
}

// ========== Init ==========
document.addEventListener('DOMContentLoaded', () => {
    loadHealth();
    loadDatasetInfo();
    loadStatus();
    loadHistory();
    loadSchema();
});