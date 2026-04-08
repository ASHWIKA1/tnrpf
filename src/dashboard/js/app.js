/**
 * NEXUS Dashboard — Main Application Logic
 * ==========================================
 * Real-time WebSocket connection, chart management, and UI updates.
 */

(function () {
    'use strict';

    // ── Configuration ──
    const CONFIG = {
        WS_RECONNECT_INTERVAL: 3000,
        POLL_INTERVAL: 5000,
        CHART_MAX_POINTS: 60,
        API_BASE: '',
    };

    // ── State ──
    const state = {
        ws: null,
        wsConnected: false,
        machines: {},
        alerts: [],
        anomalyHistory: {},
        charts: {},
        updateCount: 0,
    };

    // ── Initialization ──
    document.addEventListener('DOMContentLoaded', () => {
        initClock();
        initCharts();
        connectWebSocket();
        pollAPI();
        setInterval(pollAPI, CONFIG.POLL_INTERVAL);
    });

    // ── Clock ──
    function initClock() {
        const el = document.getElementById('clock');
        function tick() {
            const now = new Date();
            el.textContent = now.toLocaleTimeString('en-GB');
        }
        tick();
        setInterval(tick, 1000);
    }

    // ── WebSocket ──
    function connectWebSocket() {
        const protocol = location.protocol === 'https:' ? 'wss' : 'ws';
        const wsUrl = `${protocol}://${location.host}/ws`;

        try {
            state.ws = new WebSocket(wsUrl);
        } catch (e) {
            console.warn('WebSocket connection failed:', e);
            setTimeout(connectWebSocket, CONFIG.WS_RECONNECT_INTERVAL);
            return;
        }

        state.ws.onopen = () => {
            state.wsConnected = true;
            updateSystemIndicator(true);
            console.log('WebSocket connected');
        };

        state.ws.onmessage = (event) => {
            try {
                const data = JSON.parse(event.data);
                handleWSMessage(data);
            } catch (e) {
                console.error('WS parse error:', e);
            }
        };

        state.ws.onclose = () => {
            state.wsConnected = false;
            updateSystemIndicator(false);
            setTimeout(connectWebSocket, CONFIG.WS_RECONNECT_INTERVAL);
        };

        state.ws.onerror = () => {
            state.ws.close();
        };
    }

    function handleWSMessage(data) {
        if (data.type === 'state_update') {
            state.updateCount++;

            // Update machine states
            if (data.machines) {
                Object.assign(state.machines, data.machines);
                renderMachineCards();
                updateCharts(data.machines);
            }

            // Update system stats
            if (data.system) {
                updateSystemStats(data.system);
            }
        }
    }

    // ── API Polling ──
    async function pollAPI() {
        try {
            // Fetch alerts
            const alertsRes = await fetch(`${CONFIG.API_BASE}/api/alerts?limit=30`);
            if (alertsRes.ok) {
                state.alerts = await alertsRes.json();
                renderAlerts();
            }

            // Fetch inference stats
            const statsRes = await fetch(`${CONFIG.API_BASE}/api/inference/stats`);
            if (statsRes.ok) {
                const stats = await statsRes.json();
                updateInferenceStats(stats);
            }

            // Fetch storage stats
            const storageRes = await fetch(`${CONFIG.API_BASE}/api/storage/stats`);
            if (storageRes.ok) {
                const storage = await storageRes.json();
                updateStorageStats(storage);
            }

            // Fetch machines if no WS data yet
            if (Object.keys(state.machines).length === 0) {
                const machinesRes = await fetch(`${CONFIG.API_BASE}/api/machines`);
                if (machinesRes.ok) {
                    const machines = await machinesRes.json();
                    machines.forEach(m => {
                        state.machines[m.id] = {
                            name: m.name,
                            type: m.type,
                            state: m.current_state || 'unknown',
                            confidence: m.confidence || 0,
                            anomaly_score: m.anomaly_score || 0,
                            probabilities: {},
                        };
                    });
                    renderMachineCards();
                    updateMachineSelect();
                }
            }
        } catch (e) {
            // Silent fail — dashboard stays functional
        }
    }

    // ── Machine Cards ──
    function renderMachineCards() {
        const grid = document.getElementById('machineGrid');
        const entries = Object.entries(state.machines);
        document.getElementById('machineCount').textContent = `${entries.length} machines`;

        // Only rebuild if machine count changed
        if (grid.children.length !== entries.length) {
            grid.innerHTML = '';
            entries.forEach(([id, m]) => {
                grid.appendChild(createMachineCard(id, m));
            });
            updateMachineSelect();
        } else {
            entries.forEach(([id, m]) => {
                updateMachineCard(id, m);
            });
        }
    }

    function createMachineCard(id, m) {
        const card = document.createElement('div');
        card.className = 'machine-card';
        card.id = `machine-${id}`;
        card.dataset.state = m.state || 'unknown';

        const stateClass = m.state || 'unknown';
        const conf = ((m.confidence || 0) * 100).toFixed(0);
        const anomaly = (m.anomaly_score || 0).toFixed(3);
        const probs = m.probabilities || {};

        card.innerHTML = `
            <div class="machine-card-header">
                <div>
                    <div class="machine-name">${m.name || id}</div>
                    <div class="machine-type">${m.type || 'Unknown'} · ${id}</div>
                </div>
                <div class="state-badge ${stateClass}">
                    <span class="state-badge-dot"></span>
                    ${stateClass}
                </div>
            </div>
            <div class="machine-metrics">
                <div class="metric">
                    <div class="metric-value" data-metric="confidence">${conf}%</div>
                    <div class="metric-label">Confidence</div>
                </div>
                <div class="metric">
                    <div class="metric-value" data-metric="anomaly">${anomaly}</div>
                    <div class="metric-label">Anomaly</div>
                </div>
                <div class="metric">
                    <div class="metric-value" data-metric="state">${stateClass.toUpperCase()}</div>
                    <div class="metric-label">State</div>
                </div>
            </div>
            <div class="confidence-bar">
                <div class="confidence-fill ${conf > 80 ? 'high' : conf > 50 ? 'medium' : 'low'}"
                     style="width:${conf}%"></div>
            </div>
            <div class="prob-bars">
                ${['idle', 'active', 'fault', 'maintenance'].map(s => `
                    <div class="prob-bar">
                        <div class="prob-bar-track">
                            <div class="prob-bar-fill ${s}" style="height:${((probs[s] || 0) * 100)}%"></div>
                        </div>
                        <span class="prob-bar-label">${s.charAt(0).toUpperCase()}</span>
                    </div>
                `).join('')}
            </div>
        `;

        return card;
    }

    function updateMachineCard(id, m) {
        const card = document.getElementById(`machine-${id}`);
        if (!card) return;

        const stateClass = m.state || 'unknown';
        const conf = ((m.confidence || 0) * 100).toFixed(0);
        const anomaly = (m.anomaly_score || 0).toFixed(3);
        const probs = m.probabilities || {};

        card.dataset.state = stateClass;

        // Update state badge
        const badge = card.querySelector('.state-badge');
        badge.className = `state-badge ${stateClass}`;
        badge.innerHTML = `<span class="state-badge-dot"></span>${stateClass}`;

        // Update metrics
        const metrics = card.querySelectorAll('.metric-value');
        metrics.forEach(el => {
            const key = el.dataset.metric;
            if (key === 'confidence') el.textContent = `${conf}%`;
            else if (key === 'anomaly') el.textContent = anomaly;
            else if (key === 'state') el.textContent = stateClass.toUpperCase();
        });

        // Update confidence bar
        const fill = card.querySelector('.confidence-fill');
        fill.style.width = `${conf}%`;
        fill.className = `confidence-fill ${conf > 80 ? 'high' : conf > 50 ? 'medium' : 'low'}`;

        // Update probability bars
        ['idle', 'active', 'fault', 'maintenance'].forEach(s => {
            const bar = card.querySelector(`.prob-bar-fill.${s}`);
            if (bar) bar.style.height = `${((probs[s] || 0) * 100)}%`;
        });
    }

    // ── Charts ──
    function initCharts() {
        Chart.defaults.color = '#94a3b8';
        Chart.defaults.borderColor = 'rgba(255,255,255,0.05)';
        Chart.defaults.font.family = "'Inter', sans-serif";
        Chart.defaults.font.size = 11;

        // State Distribution (Doughnut)
        state.charts.state = new Chart(document.getElementById('stateChart'), {
            type: 'doughnut',
            data: {
                labels: ['Idle', 'Active', 'Fault', 'Maintenance'],
                datasets: [{
                    data: [25, 25, 25, 25],
                    backgroundColor: ['#3b82f6', '#10b981', '#ef4444', '#f59e0b'],
                    borderWidth: 0,
                    hoverOffset: 6,
                }],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                cutout: '68%',
                plugins: {
                    legend: { display: true, position: 'bottom', labels: { padding: 12, usePointStyle: true, pointStyleWidth: 8 } },
                },
            },
        });

        // Anomaly Trend (Line)
        state.charts.anomaly = new Chart(document.getElementById('anomalyChart'), {
            type: 'line',
            data: {
                labels: [],
                datasets: [
                    {
                        label: 'Anomaly Score',
                        data: [],
                        borderColor: '#f59e0b',
                        backgroundColor: 'rgba(245,158,11,0.1)',
                        borderWidth: 2,
                        fill: true,
                        tension: 0.4,
                        pointRadius: 0,
                        pointHoverRadius: 4,
                    },
                    {
                        label: 'Threshold',
                        data: [],
                        borderColor: 'rgba(239,68,68,0.5)',
                        borderWidth: 1,
                        borderDash: [5, 5],
                        fill: false,
                        pointRadius: 0,
                    },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { display: true, ticks: { maxTicksLimit: 8, font: { size: 9 } } },
                    y: { display: true, min: 0, ticks: { font: { size: 9 } } },
                },
                plugins: { legend: { display: false } },
                interaction: { intersect: false, mode: 'index' },
            },
        });

        // Utilization (Stacked Bar)
        state.charts.utilization = new Chart(document.getElementById('utilizationChart'), {
            type: 'bar',
            data: {
                labels: [],
                datasets: [
                    { label: 'Active', data: [], backgroundColor: '#10b981', borderRadius: 2 },
                    { label: 'Idle', data: [], backgroundColor: '#3b82f6', borderRadius: 2 },
                    { label: 'Maintenance', data: [], backgroundColor: '#f59e0b', borderRadius: 2 },
                    { label: 'Fault', data: [], backgroundColor: '#ef4444', borderRadius: 2 },
                ],
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                scales: {
                    x: { stacked: true, ticks: { font: { size: 9 } } },
                    y: { stacked: true, max: 100, ticks: { callback: v => v + '%', font: { size: 9 } } },
                },
                plugins: { legend: { display: true, position: 'bottom', labels: { padding: 10, usePointStyle: true, pointStyleWidth: 8, font: { size: 10 } } } },
            },
        });
    }

    function updateCharts(machines) {
        const entries = Object.entries(machines);

        // State distribution — aggregate across all machines
        const stateCounts = { idle: 0, active: 0, fault: 0, maintenance: 0 };
        entries.forEach(([, m]) => {
            const s = m.state || 'unknown';
            if (s in stateCounts) stateCounts[s]++;
        });
        state.charts.state.data.datasets[0].data = [
            stateCounts.idle, stateCounts.active, stateCounts.fault, stateCounts.maintenance,
        ];
        state.charts.state.update('none');

        // Anomaly trend — append latest average
        const avgAnomaly = entries.reduce((sum, [, m]) => sum + (m.anomaly_score || 0), 0) / Math.max(entries.length, 1);
        const timeLabel = new Date().toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit', second: '2-digit' });

        const anomalyChart = state.charts.anomaly;
        anomalyChart.data.labels.push(timeLabel);
        anomalyChart.data.datasets[0].data.push(avgAnomaly);
        anomalyChart.data.datasets[1].data.push(0.15); // Threshold line

        if (anomalyChart.data.labels.length > CONFIG.CHART_MAX_POINTS) {
            anomalyChart.data.labels.shift();
            anomalyChart.data.datasets[0].data.shift();
            anomalyChart.data.datasets[1].data.shift();
        }
        anomalyChart.update('none');

        // Utilization chart — per machine
        const utilizationChart = state.charts.utilization;
        utilizationChart.data.labels = entries.map(([, m]) => m.name || 'Machine');
        const stateMap = { active: 0, idle: 1, maintenance: 2, fault: 3 };
        utilizationChart.data.datasets.forEach(ds => { ds.data = []; });

        entries.forEach(([, m]) => {
            const probs = m.probabilities || {};
            utilizationChart.data.datasets[0].data.push(((probs.active || 0) * 100).toFixed(1));
            utilizationChart.data.datasets[1].data.push(((probs.idle || 0) * 100).toFixed(1));
            utilizationChart.data.datasets[2].data.push(((probs.maintenance || 0) * 100).toFixed(1));
            utilizationChart.data.datasets[3].data.push(((probs.fault || 0) * 100).toFixed(1));
        });
        utilizationChart.update('none');
    }

    // ── Alerts ──
    function renderAlerts() {
        const list = document.getElementById('alertsList');
        const countBadge = document.getElementById('alertCount');

        const unacked = state.alerts.filter(a => !a.acknowledged);
        countBadge.textContent = unacked.length;

        if (state.alerts.length === 0) {
            list.innerHTML = '<div class="empty-state">No active alerts</div>';
            return;
        }

        list.innerHTML = state.alerts.slice(0, 20).map(a => {
            const severity = a.severity || 'info';
            const icon = severity === 'critical' ? '⚠' : severity === 'warning' ? '!' : 'ℹ';
            const time = a.timestamp ? new Date(a.timestamp * 1000).toLocaleTimeString('en-GB') : '';

            return `
                <div class="alert-item ${severity}" data-alert-id="${a.id}">
                    <div class="alert-icon">${icon}</div>
                    <div class="alert-content">
                        <div class="alert-message">${a.message || a.type}</div>
                        <div class="alert-time">${time} · ${a.machine_id || ''}</div>
                    </div>
                    <button class="alert-dismiss" onclick="acknowledgeAlert(${a.id})" title="Dismiss">×</button>
                </div>
            `;
        }).join('');
    }

    // Global function for onclick
    window.acknowledgeAlert = async function (id) {
        try {
            await fetch(`${CONFIG.API_BASE}/api/alerts/${id}/acknowledge`, { method: 'POST' });
            state.alerts = state.alerts.filter(a => a.id !== id);
            renderAlerts();
        } catch (e) {
            console.error('Failed to acknowledge alert:', e);
        }
    };

    // ── UI Updates ──
    function updateSystemIndicator(online) {
        const el = document.getElementById('systemIndicator');
        if (online) {
            el.classList.remove('offline');
            el.querySelector('span').textContent = 'System Online';
        } else {
            el.classList.add('offline');
            el.querySelector('span').textContent = 'Reconnecting...';
        }
    }

    function updateSystemStats(sys) {
        if (sys.cpu_percent !== undefined) {
            document.getElementById('cpuUsage').textContent = `${sys.cpu_percent.toFixed(0)}%`;
        }
        if (sys.memory_mb !== undefined) {
            document.getElementById('memUsage').textContent = `${sys.memory_mb}MB`;
        }
    }

    function updateInferenceStats(stats) {
        document.getElementById('totalPredictions').textContent = formatNumber(stats.total_predictions || 0);
        document.getElementById('inferenceLatency').textContent = `${(stats.avg_inference_ms || 0).toFixed(1)}ms`;
        document.getElementById('avgLatency').textContent = `${(stats.avg_inference_ms || 0).toFixed(0)}ms`;
        document.getElementById('p95Latency').textContent = `${(stats.p95_inference_ms || 0).toFixed(1)}ms`;

        const anomalyStats = stats.anomaly_stats || {};
        document.getElementById('anomalyRate').textContent = `${((anomalyStats.anomaly_rate || 0) * 100).toFixed(1)}%`;
    }

    function updateStorageStats(storage) {
        document.getElementById('dbRecords').textContent = formatNumber(storage.telemetry_records || 0);
        document.getElementById('dbSize').textContent = `${(storage.database_size_mb || 0).toFixed(1)}MB`;
    }

    function updateMachineSelect() {
        const select = document.getElementById('stateChartMachine');
        const existing = new Set(Array.from(select.options).map(o => o.value));
        Object.entries(state.machines).forEach(([id, m]) => {
            if (!existing.has(id)) {
                const opt = document.createElement('option');
                opt.value = id;
                opt.textContent = m.name || id;
                select.appendChild(opt);
            }
        });
    }

    // ── Toast Notifications ──
    function showToast(message, type = 'info') {
        const container = document.getElementById('toastContainer');
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.textContent = message;
        container.appendChild(toast);
        setTimeout(() => toast.remove(), 5000);
    }

    // ── Utilities ──
    function formatNumber(n) {
        if (n >= 1_000_000) return (n / 1_000_000).toFixed(1) + 'M';
        if (n >= 1_000) return (n / 1_000).toFixed(1) + 'K';
        return String(n);
    }

})();
