/**
 * StocksFolio - Application Logic
 * Handles form submission, API calls, and result rendering
 */

// State management
let portfolioData = null;
let sectorChart = null;
let compositionChart = null;
let workflowInterval = null;

// DOM Elements
const elements = {
    profileForm: null,
    generateBtn: null,
    loadingOverlay: null,
    emptyState: null,
    overviewTab: null,
    holdingsTab: null,
    analysisTab: null,
    statusBadge: null
};

// Initialize on DOM load
document.addEventListener('DOMContentLoaded', () => {
    initializeElements();
    setupEventListeners();
    checkApiHealth();
});

function initializeElements() {
    elements.profileForm = document.getElementById('profileForm');
    elements.generateBtn = document.getElementById('generateBtn');
    elements.loadingOverlay = document.getElementById('loadingOverlay');
    elements.emptyState = document.getElementById('emptyState');
    elements.overviewTab = document.getElementById('overviewTab');
    elements.holdingsTab = document.getElementById('holdingsTab');
    elements.analysisTab = document.getElementById('analysisTab');
    elements.statusBadge = document.getElementById('statusBadge');
}

function setupEventListeners() {
    if (elements.profileForm) {
        elements.profileForm.addEventListener('submit', handleFormSubmit);
    }
}

// Check API health
async function checkApiHealth() {
    try {
        const response = await fetch('/health');
        if (response.ok) {
            updateStatus('connected', 'API Connected');
        } else {
            updateStatus('disconnected', 'API Error');
        }
    } catch (error) {
        updateStatus('disconnected', 'API Offline');
    }
}

function updateStatus(status, text) {
    if (elements.statusBadge) {
        elements.statusBadge.className = `status-badge ${status === 'connected' ? '' : status}`;
        elements.statusBadge.innerHTML = `● ${text}`;
    }
}

// Form submission handler
async function handleFormSubmit(e) {
    e.preventDefault();
    await generatePortfolio();
}

// Main portfolio generation function
async function generatePortfolio() {
    // Collect form data
    const capital = parseFloat(document.getElementById('capital').value);
    const goal = document.getElementById('goal').value;
    const horizon = document.getElementById('horizon').value;
    const maxLoss = parseInt(document.getElementById('maxLoss').value) || 15;
    const experience = document.getElementById('experience').value;
    const income = document.getElementById('income').value;

    // Validate
    if (!capital || capital <= 0) {
        showError('Please enter a valid investment capital amount');
        return;
    }

    if (!goal) {
        showError('Please select an investment goal');
        return;
    }

    // Show loading
    showLoading();
    updateStatus('processing', 'Processing...');

    try {
        const response = await fetch('/api/generate-portfolio', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                capital: capital,
                goal: goal || 'balanced_growth',
                horizon: horizon || '3_5_years',
                max_loss: maxLoss,
                experience: experience || 'intermediate',
                income_stability: income || 'stable'
            })
        });

        if (!response.ok) {
            const err = await response.json();
            throw new Error(err.detail || 'Failed to generate portfolio');
        }

        const data = await response.json();
        console.log('Portfolio response:', data);

        if (data.success) {
            portfolioData = data;
            displayPortfolio(data);
            updateStatus('connected', 'Complete');
        } else {
            throw new Error(data.error || 'Portfolio generation failed');
        }

    } catch (error) {
        console.error('Error:', error);
        showError('Error generating portfolio: ' + error.message);
        updateStatus('disconnected', 'Error');
    } finally {
        hideLoading();
    }
}

// Display portfolio data from agent response
function displayPortfolio(data) {
    // Hide empty state
    if (elements.emptyState) {
        elements.emptyState.style.display = 'none';
    }

    // Show all tabs
    ['overviewTab', 'holdingsTab', 'analysisTab'].forEach(tab => {
        if (elements[tab]) {
            elements[tab].style.display = 'block';
        }
    });

    // Show download button
    const downloadBtn = document.getElementById('downloadBtn');
    if (downloadBtn) {
        downloadBtn.style.display = 'inline-flex';
    }

    // Render each section based on agent data
    renderOverview(data);
    renderHoldings(data);
    renderAnalysis(data);

    // Switch to overview tab
    switchTab('overview');
}

// Render overview section
function renderOverview(data) {
    const { profile, portfolio, performance_report } = data;

    // Use the actual invested amount (sum of position values) — never raw capital
    // This directly addresses DP-383: UI reflects what was actually allocated
    const positions = portfolio?.positions || [];
    const investedAmount = positions.reduce((sum, p) => sum + (p.value || 0), 0);

    // Fallback: show entered capital if no positions parsed yet
    const displayAmount = investedAmount > 0 ? investedAmount : (profile?.capital || 0);

    // Count unique sectors
    const sectors = new Set(positions.map(p => p.sector).filter(Boolean));

    // Update stats
    document.getElementById('statCapital').textContent = displayAmount
        ? '$' + Math.round(displayAmount).toLocaleString()
        : '-';
    document.getElementById('statPositions').textContent = positions.length > 0 ? positions.length : '-';
    document.getElementById('statSectors').textContent = sectors.size > 0 ? sectors.size : '-';
    document.getElementById('statRisk').textContent = profile?.risk_score
        ? profile.risk_score + '/10'
        : '-';

    // Render charts if we have portfolio data
    if (positions.length > 0) {
        renderCharts({ positions, sector_allocation: portfolio?.sector_allocation });
    }
}

// Render holdings table
function renderHoldings(data) {
    const { portfolio, profile } = data;
    const tbody = document.getElementById('holdingsTable');

    if (!tbody) return;

    if (!portfolio?.positions || portfolio.positions.length === 0) {
        tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-secondary);padding:32px;">
            No holdings data available. Check the Analysis tab for the full report.
        </td></tr>`;
        return;
    }

    const positions = portfolio.positions;
    // Use the user's entered capital as the denominator for weight —
    // this is what DP-383 is about: weights should reflect fraction of total capital
    const totalCapital = portfolio.total_capital || profile?.capital || 1;

    // Calculate totals
    let totalValue = 0;
    let totalWeight = 0;

    const rows = positions.map(h => {
        const value = h.value != null ? h.value : (h.shares * h.price);
        // Weight from agent output; fallback to value / totalCapital
        const weight = h.weight != null ? h.weight : (totalCapital > 0 ? (value / totalCapital) * 100 : 0);
        
        totalValue += value || 0;
        totalWeight += weight || 0;

        return `
        <tr>
            <td>
                <div class="stock-cell">
                    <div class="stock-icon">${h.symbol?.slice(0, 2) || '??'}</div>
                    <div>
                        <div class="stock-name">${h.symbol || 'Unknown'}</div>
                        <div class="stock-symbol">${h.name || ''}</div>
                    </div>
                </div>
            </td>
            <td><span class="sector-badge ${getSectorType(h.sector)}">${h.sector || '-'}</span></td>
            <td>${h.shares != null ? h.shares : '-'}</td>
            <td>${h.price != null ? '$' + h.price.toFixed(2) : '-'}</td>
            <td>${value != null ? '$' + Math.round(value).toLocaleString() : '-'}</td>
            <td>
                <div style="display:flex;align-items:center;gap:8px;">
                    <div class="weight-bar">
                        <div class="weight-fill" style="width:${Math.min(weight, 100)}%"></div>
                    </div>
                    <span>${weight.toFixed(1)}%</span>
                </div>
            </td>
        </tr>
    `;
    }).join('');

    // Calculate cash reserve
    const cashReserve = portfolio.cash_reserve?.amount || (totalCapital - totalValue);
    const cashWeight = totalCapital > 0 ? (cashReserve / totalCapital) * 100 : 0;

    // Add total row with cash reserve info
    const totalRow = `
        <tr style="border-top: 2px solid var(--border-color); background: var(--bg-input);">
            <td colspan="2" style="font-weight: 600;">
                <div style="display: flex; align-items: center; gap: 8px;">
                    💰 Cash Reserve
                </div>
            </td>
            <td>-</td>
            <td>-</td>
            <td style="font-weight: 600;">$${Math.round(cashReserve).toLocaleString()}</td>
            <td>
                <div style="display:flex;align-items:center;gap:8px;">
                    <div class="weight-bar" style="background: var(--bg-secondary);">
                        <div class="weight-fill" style="width:${Math.min(cashWeight, 100)}%; background: var(--text-secondary);"></div>
                    </div>
                    <span>${cashWeight.toFixed(1)}%</span>
                </div>
            </td>
        </tr>
        <tr style="background: linear-gradient(135deg, var(--accent-primary) 0%, var(--accent-secondary) 100%); color: white;">
            <td colspan="2" style="font-weight: 700; font-size: 1.1em;">
                📊 TOTAL PORTFOLIO
            </td>
            <td>-</td>
            <td>-</td>
            <td style="font-weight: 700; font-size: 1.1em;">$${Math.round(totalCapital).toLocaleString()}</td>
            <td style="font-weight: 600;">
                100%
            </td>
        </tr>
    `;

    tbody.innerHTML = rows + totalRow;
}

// Clean the final report by removing JSON blocks and user profile
function cleanFinalReport(text) {
    if (!text) return '';
    
    // Remove JSON code blocks (```json ... ```)
    let cleaned = text.replace(/```json[\s\S]*?```/g, '');
    
    // Remove the initial confirmation message
    cleaned = cleaned.replace(/^I have your profile\..*?\n+/i, '');
    cleaned = cleaned.replace(/^I cannot generate.*?\n+/gi, '');
    
    // Remove any remaining raw JSON objects at the start
    cleaned = cleaned.replace(/^\s*\{[\s\S]*?\}\s*/g, '');
    
    // Find where the actual report starts (look for markdown headers)
    const reportStart = cleaned.search(/^#\s+Portfolio|^#\s+Investment|Executive Summary/im);
    if (reportStart > 0) {
        cleaned = cleaned.substring(reportStart);
    }
    
    // Clean up extra whitespace
    cleaned = cleaned.replace(/\n{3,}/g, '\n\n').trim();
    
    return cleaned;
}

// Render analysis section with agent outputs
function renderAnalysis(data) {
    const content = document.getElementById('analysisContent');
    if (!content) return;

    const { macro_outlook, top_sectors, selected_stocks, portfolio, performance_report, backtest_results, final_report, raw_response, profile } = data;

    let html = '';
    
    // Risk Allocation Target section
    const riskScore = profile?.risk_score || 5;
    const riskCategory = profile?.risk_category || 'Moderate';
    
    // Determine target allocation based on risk score
    let targetInvested, targetCash, riskLevel;
    if (riskScore <= 3) {
        targetInvested = 85;
        targetCash = 15;
        riskLevel = 'Conservative';
    } else if (riskScore <= 6) {
        targetInvested = 93;
        targetCash = 7;
        riskLevel = 'Moderate';
    } else {
        targetInvested = 97;
        targetCash = 3;
        riskLevel = 'Aggressive';
    }
    
    // Calculate actual allocation
    const totalCapital = portfolio?.total_capital || profile?.capital || 0;
    const investedAmount = portfolio?.invested_capital || 
        (portfolio?.positions?.reduce((sum, p) => sum + (p.value || 0), 0) || 0);
    const cashAmount = portfolio?.cash_reserve?.amount || (totalCapital - investedAmount);
    const actualInvestedPct = totalCapital > 0 ? (investedAmount / totalCapital * 100) : 0;
    const actualCashPct = totalCapital > 0 ? (cashAmount / totalCapital * 100) : 0;
    
    html += `
        <div class="card" style="margin-bottom: 20px;">
            <div class="card-header">
                <div class="card-title">📊 Risk-Based Allocation Strategy</div>
                <span class="sector-badge ${riskScore <= 3 ? 'defensive' : riskScore <= 6 ? 'mixed' : 'cyclical'}" style="font-size: 0.9em;">
                    Risk Score: ${riskScore}/10 (${riskCategory})
                </span>
            </div>
            <div style="padding: 16px;">
                <div style="display: grid; grid-template-columns: repeat(3, 1fr); gap: 16px; margin-bottom: 20px;">
                    <div style="padding: 12px; background: ${riskScore <= 3 ? 'rgba(16, 185, 129, 0.1)' : 'var(--bg-input)'}; border-radius: 8px; text-align: center; ${riskScore <= 3 ? 'border: 2px solid var(--success);' : ''}">
                        <div style="font-size: 0.8em; color: var(--text-secondary);">Conservative (1-3)</div>
                        <div style="font-size: 1.2em; font-weight: 600; margin: 4px 0;">85% / 15%</div>
                        <div style="font-size: 0.75em; color: var(--text-secondary);">Invested / Cash</div>
                    </div>
                    <div style="padding: 12px; background: ${riskScore > 3 && riskScore <= 6 ? 'rgba(245, 158, 11, 0.1)' : 'var(--bg-input)'}; border-radius: 8px; text-align: center; ${riskScore > 3 && riskScore <= 6 ? 'border: 2px solid var(--warning);' : ''}">
                        <div style="font-size: 0.8em; color: var(--text-secondary);">Moderate (4-6)</div>
                        <div style="font-size: 1.2em; font-weight: 600; margin: 4px 0;">93% / 7%</div>
                        <div style="font-size: 0.75em; color: var(--text-secondary);">Invested / Cash</div>
                    </div>
                    <div style="padding: 12px; background: ${riskScore > 6 ? 'rgba(239, 68, 68, 0.1)' : 'var(--bg-input)'}; border-radius: 8px; text-align: center; ${riskScore > 6 ? 'border: 2px solid var(--danger);' : ''}">
                        <div style="font-size: 0.8em; color: var(--text-secondary);">Aggressive (7-10)</div>
                        <div style="font-size: 1.2em; font-weight: 600; margin: 4px 0;">97% / 3%</div>
                        <div style="font-size: 0.75em; color: var(--text-secondary);">Invested / Cash</div>
                    </div>
                </div>
                
                <div style="background: var(--bg-input); border-radius: 8px; padding: 16px;">
                    <div style="display: flex; justify-content: space-between; margin-bottom: 12px;">
                        <span style="font-weight: 600;">Your Allocation (${riskLevel})</span>
                        <span style="color: var(--text-secondary);">Target: ${targetInvested}% invested / ${targetCash}% cash</span>
                    </div>
                    <div style="display: flex; gap: 20px;">
                        <div style="flex: 1;">
                            <div style="display: flex; justify-content: space-between; font-size: 0.9em; margin-bottom: 4px;">
                                <span>💼 Invested</span>
                                <span style="font-weight: 600;">$${Math.round(investedAmount).toLocaleString()} (${actualInvestedPct.toFixed(1)}%)</span>
                            </div>
                            <div style="height: 8px; background: var(--bg-secondary); border-radius: 4px; overflow: hidden;">
                                <div style="height: 100%; width: ${actualInvestedPct}%; background: linear-gradient(90deg, var(--accent-primary), var(--accent-secondary));"></div>
                            </div>
                        </div>
                        <div style="flex: 1;">
                            <div style="display: flex; justify-content: space-between; font-size: 0.9em; margin-bottom: 4px;">
                                <span>💰 Cash Reserve</span>
                                <span style="font-weight: 600;">$${Math.round(cashAmount).toLocaleString()} (${actualCashPct.toFixed(1)}%)</span>
                            </div>
                            <div style="height: 8px; background: var(--bg-secondary); border-radius: 4px; overflow: hidden;">
                                <div style="height: 100%; width: ${actualCashPct}%; background: var(--text-secondary);"></div>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    `;
    
    // Check if we have agent reasoning data
    const hasAgentData = macro_outlook || top_sectors || selected_stocks || performance_report || backtest_results;

    // If we have the final report, render it prominently (cleaned)
    if (final_report || raw_response) {
        const cleanedReport = cleanFinalReport(final_report || raw_response);
        
        if (cleanedReport) {
            html += `
                <div class="card agent-response-card">
                    <div class="card-header">
                        <div class="card-title">📊 Portfolio Investment Report</div>
                    </div>
                    <div class="agent-response-content" id="finalReportContent">
                        ${formatMarkdown(cleanedReport)}
                    </div>
                </div>
            `;
        }
    }

    // Agent reasoning in collapsible section
    if (hasAgentData) {
        
        // Macro Outlook from Agent
        if (macro_outlook) {
            html += renderMacroSection(macro_outlook);
        }

        // Sector Selection from Agent
        if (top_sectors) {
            html += renderSectorsSection(top_sectors);
        }

        // Stock Selection Analysis from Agent
        if (selected_stocks) {
            html += renderStocksSection(selected_stocks);
        }

        // Performance Analysis from Agent
        if (performance_report) {
            html += renderPerformanceSection(performance_report);
        }

        // Backtest Results from Agent
        if (backtest_results) {
            html += renderBacktestSection(backtest_results);
        }
        

    }

    // If no agent data yet, show waiting message
    if (!final_report && !raw_response && !hasAgentData) {
        html += `
            <div class="card">
                <div class="card-header">
                    <div class="card-title">⏳ Generating Portfolio...</div>
                </div>
                <div style="padding: 20px; background: var(--bg-input); border-radius: 8px;">
                    <p>Your profile has been submitted. The AI agent is analyzing your requirements...</p>
                    <p style="margin-top: 12px; color: var(--text-secondary);">
                        The agent will perform: Macro Analysis → Sector Selection → Stock Picking → 
                        Portfolio Construction → Performance Analysis → Backtesting → Report Generation
                    </p>
                </div>
            </div>
        `;
    }

    content.innerHTML = html;
}

// Toggle agent reasoning section visibility
function toggleAgentReasoning() {
    const content = document.getElementById('agentReasoningContent');
    const icon = document.getElementById('agentReasoningIcon');
    
    if (content && icon) {
        const isHidden = content.style.display === 'none';
        content.style.display = isHidden ? 'block' : 'none';
        icon.textContent = isHidden ? '▼' : '▶';
    }
}

// Section renderers for agent outputs
function renderMacroSection(macro) {
    const sentiment = macro.market_sentiment || 'neutral';
    const sentimentColor = sentiment.includes('bullish') ? 'var(--success)' : 
                          sentiment.includes('bearish') ? 'var(--danger)' : 'var(--warning)';

    return `
        <div class="card">
            <div class="card-header">
                <div class="card-title">🌍 Macroeconomic Analysis</div>
                <span style="color: ${sentimentColor}; font-weight: 600; text-transform: uppercase;">
                    ${sentiment}
                </span>
            </div>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value ${sentiment.includes('bullish') ? 'positive' : 'neutral'}">
                        ${macro.confidence_score || '-'}%
                    </div>
                    <div class="metric-label">Confidence</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">${macro.economic_summary?.gdp_assessment || '-'}</div>
                    <div class="metric-label">GDP</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">${macro.economic_summary?.inflation_assessment || '-'}</div>
                    <div class="metric-label">Inflation</div>
                </div>
            </div>
            ${macro.sector_implications?.favored ? `
                <div style="margin-top: 16px;">
                    <strong>Favored Sectors:</strong>
                    ${macro.sector_implications.favored.map(s => 
                        `<span class="sector-badge" style="margin: 0 4px;">${s}</span>`
                    ).join('')}
                </div>
            ` : ''}
            ${macro.recommendation ? `
                <p style="margin-top: 12px; color: var(--text-secondary); font-style: italic;">
                    ${macro.recommendation}
                </p>
            ` : ''}
        </div>
    `;
}

function renderSectorsSection(sectors) {
    const sectorList = sectors.sectors || sectors.top_sectors || [];
    
    return `
        <div class="card">
            <div class="card-header">
                <div class="card-title">🎯 Sector Selection</div>
            </div>
            <div style="display: flex; gap: 12px; flex-wrap: wrap;">
                ${sectorList.map(s => {
                    const alloc = s.expected_allocation ?? s.weight;
                    const stype = s.sector_type || s.type;
                    return `
                    <div style="background: var(--bg-input); padding: 16px; border-radius: 8px; min-width: 140px;">
                        <div style="font-weight: 600;">${s.name || s.sector || s}</div>
                        ${alloc != null ? `<div style="font-size: 24px; font-weight: 700; color: var(--accent-primary);">${alloc}%</div>` : ''}
                        ${stype ? `<div class="sector-badge ${stype}">${stype}</div>` : ''}
                    </div>
                `; }).join('')}
            </div>
            ${sectors.rationale || sectors.selection_rationale ? `
                <p style="margin-top: 16px; color: var(--text-secondary);">
                    ${sectors.rationale || sectors.selection_rationale}
                </p>
            ` : ''}
        </div>
    `;
}

function renderStocksSection(stocks) {
    const stockList = stocks.stocks || [];
    
    return `
        <div class="card">
            <div class="card-header">
                <div class="card-title">📈 Stock Selection Analysis</div>
                <span style="color: var(--text-secondary);">
                    ${stocks.total_candidates_analyzed || stockList.length} candidates analyzed
                </span>
            </div>
            ${stockList.length > 0 ? `
                <div class="table-container">
                    <table>
                        <thead>
                            <tr>
                                <th>Stock</th>
                                <th>Sector</th>
                                <th>Score</th>
                                <th>Investment Thesis</th>
                            </tr>
                        </thead>
                        <tbody>
                            ${stockList.map(s => `
                                <tr>
                                    <td><strong>${s.symbol}</strong> - ${s.name || ''}</td>
                                    <td><span class="sector-badge">${s.sector || '-'}</span></td>
                                    <td><span style="color: var(--success); font-weight: 600;">${s.composite_score || '-'}/100</span></td>
                                    <td style="max-width: 300px; white-space: normal;">${s.investment_thesis || '-'}</td>
                                </tr>
                            `).join('')}
                        </tbody>
                    </table>
                </div>
            ` : '<p>No stocks selected yet.</p>'}
            ${stocks.selection_summary ? `
                <p style="margin-top: 16px; color: var(--text-secondary);">${stocks.selection_summary}</p>
            ` : ''}
        </div>
    `;
}

function renderPerformanceSection(perf) {
    // New typed schema nests under summary/risk_metrics/...; fall back to old flat keys.
    const num = (v) => (v === null || v === undefined) ? '-' : v;
    const s = perf.summary || perf;
    const rm = perf.risk_metrics || {};
    const expRet = s.expected_annual_return ?? perf.expected_return;
    const vol = s.portfolio_volatility ?? perf.volatility;
    const sharpe = s.sharpe_ratio ?? perf.sharpe_ratio;
    const assessment = perf.risk_return_profile?.profile_assessment || perf.risk_assessment;
    const insights = perf.key_insights || [];

    return `
        <div class="card">
            <div class="card-header">
                <div class="card-title">📊 Performance Projections</div>
            </div>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value positive">${num(expRet)}%</div>
                    <div class="metric-label">Expected Return</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value neutral">${num(vol)}%</div>
                    <div class="metric-label">Volatility</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">${num(sharpe)}</div>
                    <div class="metric-label">Sharpe Ratio</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">${num(s.portfolio_beta)}</div>
                    <div class="metric-label">Beta</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value negative">${num(rm.max_drawdown)}%</div>
                    <div class="metric-label">Max Drawdown</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">${num(s.dividend_yield)}%</div>
                    <div class="metric-label">Dividend Yield</div>
                </div>
            </div>
            ${insights.length ? `
                <ul style="margin-top: 16px; color: var(--text-secondary);">
                    ${insights.map(i => `<li>${i}</li>`).join('')}
                </ul>
            ` : ''}
            ${assessment ? `
                <div style="margin-top: 12px; padding: 16px; background: var(--bg-input); border-radius: 8px;">
                    <strong>Risk/Return Assessment:</strong>
                    <p style="margin-top: 8px; color: var(--text-secondary);">${assessment}</p>
                </div>
            ` : ''}
        </div>
    `;
}

function renderBacktestSection(backtest) {
    // New typed schema nests under portfolio_performance/benchmark_comparison/...
    const num = (v) => (v === null || v === undefined) ? '-' : v;
    const pp = backtest.portfolio_performance || backtest;
    const bc = backtest.benchmark_comparison || {};
    const vs = backtest.validation_summary || {};
    const period = backtest.backtest_period || {};
    const totalRet = pp.total_return ?? backtest.portfolio_return;
    const benchRet = bc.benchmark_return ?? backtest.sp500_return;
    const excess = bc.excess_return ?? backtest.alpha;
    const findings = (vs.key_findings || []).join(' ') || backtest.summary || backtest.conclusion;
    const validation = vs.model_validation;
    const totalMonths = (pp.positive_months || 0) + (pp.negative_months || 0);
    const winRate = totalMonths ? Math.round((pp.positive_months / totalMonths) * 100) : null;

    return `
        <div class="card">
            <div class="card-header">
                <div class="card-title">🔬 Historical Backtest${period.start_date ? ` (${period.start_date} → ${period.end_date})` : ''}</div>
                ${validation ? `<span class="sector-badge ${validation === 'passes' ? 'defensive' : validation === 'fails' ? 'cyclical' : 'mixed'}">${validation}</span>` : ''}
            </div>
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-value ${(totalRet || 0) >= 0 ? 'positive' : 'negative'}">${num(totalRet)}%</div>
                    <div class="metric-label">Portfolio Return</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">${num(benchRet)}%</div>
                    <div class="metric-label">S&P 500 Return</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value ${(excess || 0) >= 0 ? 'positive' : 'negative'}">${num(excess)}%</div>
                    <div class="metric-label">Excess Return</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value negative">${num(pp.max_drawdown)}%</div>
                    <div class="metric-label">Max Drawdown</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">${num(pp.sharpe_ratio)}</div>
                    <div class="metric-label">Sharpe</div>
                </div>
                <div class="metric-card">
                    <div class="metric-value">${winRate != null ? winRate + '%' : '-'}</div>
                    <div class="metric-label">Win Rate (months)</div>
                </div>
            </div>
            ${findings ? `
                <p style="margin-top: 16px; color: var(--text-secondary);">${findings}</p>
            ` : ''}
            ${(vs.caveats || []).length ? `
                <details style="margin-top: 8px; color: var(--text-secondary); font-size: 0.85em;">
                    <summary>Caveats</summary>
                    <ul>${vs.caveats.map(c => `<li>${c}</li>`).join('')}</ul>
                </details>
            ` : ''}
        </div>
    `;
}

// Render charts
function renderCharts(portfolio) {
    const positions = portfolio.positions || [];
    
    // Build sector data
    const sectorData = positions.reduce((acc, p) => {
        const sector = p.sector || 'Other';
        acc[sector] = (acc[sector] || 0) + (p.weight || 0);
        return acc;
    }, {});

    const colors = ['#1a73e8', '#34a853', '#fbbc04', '#ea4335', '#9334e6', '#e91e63', '#00bcd4', '#ff9800'];

    // Sector pie chart
    if (sectorChart) sectorChart.destroy();
    const sectorCtx = document.getElementById('sectorChart')?.getContext('2d');
    if (sectorCtx && Object.keys(sectorData).length > 0) {
        sectorChart = new Chart(sectorCtx, {
            type: 'doughnut',
            data: {
                labels: Object.keys(sectorData),
                datasets: [{
                    data: Object.values(sectorData),
                    backgroundColor: colors.slice(0, Object.keys(sectorData).length),
                    borderWidth: 0
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'right',
                        labels: { color: '#e8eaed', padding: 12, font: { size: 12 } }
                    }
                }
            }
        });
    }

    // Composition bar chart
    if (compositionChart) compositionChart.destroy();
    const compCtx = document.getElementById('compositionChart')?.getContext('2d');
    if (compCtx && positions.length > 0) {
        compositionChart = new Chart(compCtx, {
            type: 'bar',
            data: {
                labels: positions.map(s => s.symbol),
                datasets: [{
                    label: 'Weight (%)',
                    data: positions.map(s => s.weight || 0),
                    backgroundColor: '#1a73e8',
                    borderRadius: 4
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                indexAxis: 'y',
                plugins: { legend: { display: false } },
                scales: {
                    x: { grid: { color: '#3c4043' }, ticks: { color: '#9aa0a6' } },
                    y: { grid: { display: false }, ticks: { color: '#e8eaed' } }
                }
            }
        });
    }
}

// Tab switching — only shows tab content when a portfolio has been generated
function switchTab(tab) {
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    document.querySelector(`.tab[onclick="switchTab('${tab}')"]`)?.classList.add('active');

    // If no portfolio data yet, keep tabs hidden and show empty state
    if (!portfolioData) {
        const tabs = ['overview', 'holdings', 'analysis'];
        tabs.forEach(t => {
            const el = document.getElementById(`${t}Tab`);
            if (el) el.style.display = 'none';
        });
        if (elements.emptyState) elements.emptyState.style.display = 'block';
        return;
    }

    // Hide empty state and show the selected tab
    if (elements.emptyState) elements.emptyState.style.display = 'none';

    const tabs = ['overview', 'holdings', 'analysis'];
    tabs.forEach(t => {
        const el = document.getElementById(`${t}Tab`);
        if (el) {
            el.style.display = t === tab ? 'block' : 'none';
        }
    });
}

// Loading overlay
function showLoading() {
    if (elements.loadingOverlay) {
        elements.loadingOverlay.classList.add('active');
    }
    if (elements.generateBtn) {
        elements.generateBtn.disabled = true;
    }

    // Animate loading steps
    const steps = ['step1', 'step2', 'step3', 'step4', 'step5', 'step6', 'step7'];
    let currentStep = 0;

    workflowInterval = setInterval(() => {
        if (currentStep > 0 && currentStep <= steps.length) {
            const prevEl = document.getElementById(steps[currentStep - 1]);
            if (prevEl) {
                prevEl.classList.remove('active');
                prevEl.classList.add('done');
            }
        }
        if (currentStep < steps.length) {
            const currEl = document.getElementById(steps[currentStep]);
            if (currEl) {
                currEl.classList.add('active');
            }
            currentStep++;
        }
    }, 2000);
}

function hideLoading() {
    clearInterval(workflowInterval);
    if (elements.loadingOverlay) {
        elements.loadingOverlay.classList.remove('active');
    }
    if (elements.generateBtn) {
        elements.generateBtn.disabled = false;
    }
    // Reset step states
    ['step1', 'step2', 'step3', 'step4', 'step5', 'step6', 'step7'].forEach(id => {
        const el = document.getElementById(id);
        if (el) {
            el.classList.remove('active', 'done');
        }
    });
}

// Reset form — DP-384: fully clear all state so no previous data remains visible
function resetForm() {
    portfolioData = null;

    if (elements.profileForm) {
        elements.profileForm.reset();
    }

    // Show empty state, hide all tab content panels
    if (elements.emptyState) {
        elements.emptyState.style.display = 'block';
    }
    ['overviewTab', 'holdingsTab', 'analysisTab'].forEach(tab => {
        if (elements[tab]) {
            elements[tab].style.display = 'none';
        }
    });

    // Reset tab button active state — Overview is the default active tab
    document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
    const overviewTabBtn = document.querySelector(".tab[onclick=\"switchTab('overview')\"]");
    if (overviewTabBtn) overviewTabBtn.classList.add('active');

    // Hide download button
    const downloadBtn = document.getElementById('downloadBtn');
    if (downloadBtn) {
        downloadBtn.style.display = 'none';
    }

    // Reset stat cards to default state
    ['statCapital', 'statPositions', 'statSectors', 'statRisk'].forEach(id => {
        const el = document.getElementById(id);
        if (el) el.textContent = '-';
    });

    // Clear holdings table
    const tbody = document.getElementById('holdingsTable');
    if (tbody) tbody.innerHTML = '';

    // Clear analysis content
    const analysisContent = document.getElementById('analysisContent');
    if (analysisContent) analysisContent.innerHTML = '';

    // Destroy charts and clear canvas so no ghost image lingers
    if (sectorChart) { sectorChart.destroy(); sectorChart = null; }
    if (compositionChart) { compositionChart.destroy(); compositionChart = null; }

    // Explicitly blank out the canvas elements so the old drawing is gone
    ['sectorChart', 'compositionChart'].forEach(id => {
        const canvas = document.getElementById(id);
        if (canvas) {
            const ctx = canvas.getContext('2d');
            if (ctx) ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
    });

    checkApiHealth();
}

// Utility functions
function getSectorType(sector) {
    const defensive = ['Utilities', 'Consumer Staples', 'Healthcare'];
    const growth = ['Technology', 'Consumer Discretionary', 'Communication Services'];
    const income = ['Real Estate', 'Energy'];
    
    if (defensive.includes(sector)) return 'defensive';
    if (growth.includes(sector)) return 'growth';
    if (income.includes(sector)) return 'income';
    return '';
}

function formatMarkdown(text) {
    if (!text) return '';
    
    // Basic markdown to HTML conversion
    let html = text
        // Escape HTML
        .replace(/</g, '&lt;').replace(/>/g, '&gt;')
        // Headers
        .replace(/^### (.*$)/gm, '<h3>$1</h3>')
        .replace(/^## (.*$)/gm, '<h2>$1</h2>')
        .replace(/^# (.*$)/gm, '<h1>$1</h1>')
        // Bold
        .replace(/\*\*(.*?)\*\*/g, '<strong>$1</strong>')
        // Italic
        .replace(/\*(.*?)\*/g, '<em>$1</em>')
        // Code blocks
        .replace(/```(\w*)\n([\s\S]*?)```/g, '<pre><code>$2</code></pre>')
        // Inline code
        .replace(/`(.*?)`/g, '<code>$1</code>')
        // Lists
        .replace(/^\s*[-*] (.*$)/gm, '<li>$1</li>')
        // Numbered lists
        .replace(/^\s*\d+\. (.*$)/gm, '<li>$1</li>')
        // Line breaks
        .replace(/\n\n/g, '</p><p>')
        .replace(/\n/g, '<br>');

    // Wrap in paragraph
    html = '<p>' + html + '</p>';
    
    // Fix list wrapping
    html = html.replace(/(<li>.*<\/li>)/gs, '<ul>$1</ul>');
    
    return html;
}

function showError(message) {
    alert(message);
}

// Generate PDF of the portfolio
function downloadPortfolioPDF() {
    if (!portfolioData) {
        showError('No portfolio data to download');
        return;
    }

    const { profile, portfolio, macro_outlook, top_sectors, selected_stocks, performance_report, backtest_results, final_report, raw_response } = portfolioData;
    const positions = portfolio?.positions || [];
    const totalValue = positions.reduce((sum, p) => sum + (p.value || 0), 0);
    const sectors = [...new Set(positions.map(p => p.sector).filter(Boolean))];

    // Build PDF content
    const pdfContent = document.createElement('div');
    pdfContent.style.cssText = 'font-family: Arial, sans-serif; color: #333; padding: 20px; max-width: 800px;';
    
    // Header
    pdfContent.innerHTML = `
        <div style="text-align: center; margin-bottom: 30px; border-bottom: 3px solid #1a73e8; padding-bottom: 20px;">
            <h1 style="color: #1a73e8; margin: 0;">📈 Portfolio Investment Report</h1>
            <p style="color: #666; margin-top: 8px;">Generated by StocksFolio</p>
            <p style="color: #999; font-size: 12px;">Date: ${new Date().toLocaleDateString('en-US', { year: 'numeric', month: 'long', day: 'numeric' })}</p>
        </div>

        <!-- Investment Profile Section -->
        <div style="margin-bottom: 30px; background: #f8f9fa; padding: 20px; border-radius: 8px;">
            <h2 style="color: #1a73e8; margin-top: 0; border-bottom: 2px solid #1a73e8; padding-bottom: 8px;">📋 Investment Profile</h2>
            <table style="width: 100%; border-collapse: collapse;">
                <tr>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee;"><strong>Investment Capital:</strong></td>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee; text-align: right;">$${profile?.capital?.toLocaleString() || '-'}</td>
                </tr>
                <tr>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee;"><strong>Investment Goal:</strong></td>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee; text-align: right;">${profile?.investment_goal?.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase()) || '-'}</td>
                </tr>
                <tr>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee;"><strong>Time Horizon:</strong></td>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee; text-align: right;">${profile?.time_horizon?.replace(/_/g, ' ') || '-'}</td>
                </tr>
                <tr>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee;"><strong>Risk Score:</strong></td>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee; text-align: right;">${profile?.risk_score || '-'}/10 (${profile?.risk_category || '-'})</td>
                </tr>
                <tr>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee;"><strong>Max Acceptable Loss:</strong></td>
                    <td style="padding: 8px 0; border-bottom: 1px solid #eee; text-align: right;">${profile?.max_loss_percent || '-'}%</td>
                </tr>
                <tr>
                    <td style="padding: 8px 0;"><strong>Experience Level:</strong></td>
                    <td style="padding: 8px 0; text-align: right;">${profile?.investment_experience?.replace(/\b\w/g, l => l.toUpperCase()) || '-'}</td>
                </tr>
            </table>
        </div>

        <!-- Portfolio Overview Section -->
        <div style="margin-bottom: 30px;">
            <h2 style="color: #34a853; margin-top: 0; border-bottom: 2px solid #34a853; padding-bottom: 8px;">📊 Portfolio Overview</h2>
            <div style="display: flex; gap: 15px; flex-wrap: wrap;">
                <div style="flex: 1; min-width: 150px; background: #e8f5e9; padding: 15px; border-radius: 8px; text-align: center;">
                    <div style="font-size: 24px; font-weight: bold; color: #34a853;">$${totalValue.toLocaleString()}</div>
                    <div style="color: #666; font-size: 12px;">Total Invested</div>
                </div>
                <div style="flex: 1; min-width: 150px; background: #e3f2fd; padding: 15px; border-radius: 8px; text-align: center;">
                    <div style="font-size: 24px; font-weight: bold; color: #1a73e8;">${positions.length}</div>
                    <div style="color: #666; font-size: 12px;">Positions</div>
                </div>
                <div style="flex: 1; min-width: 150px; background: #fff3e0; padding: 15px; border-radius: 8px; text-align: center;">
                    <div style="font-size: 24px; font-weight: bold; color: #fb8c00;">${sectors.length}</div>
                    <div style="color: #666; font-size: 12px;">Sectors</div>
                </div>
            </div>
        </div>

        <!-- Holdings Section -->
        <div style="margin-bottom: 30px;">
            <h2 style="color: #9c27b0; margin-top: 0; border-bottom: 2px solid #9c27b0; padding-bottom: 8px;">💼 Portfolio Holdings</h2>
            <table style="width: 100%; border-collapse: collapse; font-size: 13px;">
                <thead>
                    <tr style="background: #f5f5f5;">
                        <th style="padding: 10px; text-align: left; border-bottom: 2px solid #ddd;">Symbol</th>
                        <th style="padding: 10px; text-align: left; border-bottom: 2px solid #ddd;">Name</th>
                        <th style="padding: 10px; text-align: left; border-bottom: 2px solid #ddd;">Sector</th>
                        <th style="padding: 10px; text-align: right; border-bottom: 2px solid #ddd;">Shares</th>
                        <th style="padding: 10px; text-align: right; border-bottom: 2px solid #ddd;">Price</th>
                        <th style="padding: 10px; text-align: right; border-bottom: 2px solid #ddd;">Value</th>
                        <th style="padding: 10px; text-align: right; border-bottom: 2px solid #ddd;">Weight</th>
                    </tr>
                </thead>
                <tbody>
                    ${positions.map(h => {
                        const value = h.value || (h.shares * h.price);
                        const weight = h.weight || (profile?.capital > 0 ? (value / profile.capital) * 100 : 0);
                        return `
                            <tr>
                                <td style="padding: 10px; border-bottom: 1px solid #eee; font-weight: bold;">${h.symbol || '-'}</td>
                                <td style="padding: 10px; border-bottom: 1px solid #eee;">${h.name || '-'}</td>
                                <td style="padding: 10px; border-bottom: 1px solid #eee;">${h.sector || '-'}</td>
                                <td style="padding: 10px; border-bottom: 1px solid #eee; text-align: right;">${h.shares || '-'}</td>
                                <td style="padding: 10px; border-bottom: 1px solid #eee; text-align: right;">$${h.price?.toFixed(2) || '-'}</td>
                                <td style="padding: 10px; border-bottom: 1px solid #eee; text-align: right;">$${value?.toLocaleString() || '-'}</td>
                                <td style="padding: 10px; border-bottom: 1px solid #eee; text-align: right;">${weight?.toFixed(1) || 0}%</td>
                            </tr>
                        `;
                    }).join('')}
                </tbody>
            </table>
        </div>

        ${macro_outlook ? `
        <!-- Market Analysis Section -->
        <div style="margin-bottom: 30px; background: #f8f9fa; padding: 20px; border-radius: 8px;">
            <h2 style="color: #00bcd4; margin-top: 0; border-bottom: 2px solid #00bcd4; padding-bottom: 8px;">🌍 Market Analysis</h2>
            <p><strong>Market Sentiment:</strong> <span style="color: ${macro_outlook.market_sentiment?.includes('bullish') ? '#34a853' : macro_outlook.market_sentiment?.includes('bearish') ? '#ea4335' : '#fb8c00'}; text-transform: uppercase;">${macro_outlook.market_sentiment || '-'}</span></p>
            <p><strong>Confidence:</strong> ${macro_outlook.confidence_score || '-'}%</p>
            ${macro_outlook.recommendation ? `<p><strong>Recommendation:</strong> ${macro_outlook.recommendation}</p>` : ''}
            ${macro_outlook.sector_implications?.favored ? `<p><strong>Favored Sectors:</strong> ${macro_outlook.sector_implications.favored.join(', ')}</p>` : ''}
        </div>
        ` : ''}

        ${performance_report ? `
        <!-- Performance Projections -->
        <div style="margin-bottom: 30px;">
            <h2 style="color: #ff9800; margin-top: 0; border-bottom: 2px solid #ff9800; padding-bottom: 8px;">📈 Performance Projections</h2>
            <div style="display: flex; gap: 15px; flex-wrap: wrap;">
                <div style="flex: 1; min-width: 120px; background: #e8f5e9; padding: 15px; border-radius: 8px; text-align: center;">
                    <div style="font-size: 20px; font-weight: bold; color: #34a853;">${(performance_report.summary || performance_report).expected_annual_return ?? performance_report.expected_return ?? '-'}%</div>
                    <div style="color: #666; font-size: 11px;">Expected Return</div>
                </div>
                <div style="flex: 1; min-width: 120px; background: #fff3e0; padding: 15px; border-radius: 8px; text-align: center;">
                    <div style="font-size: 20px; font-weight: bold; color: #fb8c00;">${(performance_report.summary || performance_report).portfolio_volatility ?? performance_report.volatility ?? '-'}%</div>
                    <div style="color: #666; font-size: 11px;">Volatility</div>
                </div>
                <div style="flex: 1; min-width: 120px; background: #e3f2fd; padding: 15px; border-radius: 8px; text-align: center;">
                    <div style="font-size: 20px; font-weight: bold; color: #1a73e8;">${(performance_report.summary || performance_report).sharpe_ratio ?? '-'}</div>
                    <div style="color: #666; font-size: 11px;">Sharpe Ratio</div>
                </div>
            </div>
        </div>
        ` : ''}

        ${backtest_results ? `
        <!-- Backtest Results -->
        <div style="margin-bottom: 30px; background: #f3e5f5; padding: 20px; border-radius: 8px;">
            <h2 style="color: #9c27b0; margin-top: 0; border-bottom: 2px solid #9c27b0; padding-bottom: 8px;">🔬 Historical Backtest</h2>
            <p><strong>Portfolio Return:</strong> ${(backtest_results.portfolio_performance || backtest_results).total_return ?? backtest_results.portfolio_return ?? '-'}%</p>
            <p><strong>Benchmark (S&P 500):</strong> ${(backtest_results.benchmark_comparison || backtest_results).benchmark_return ?? backtest_results.sp500_return ?? '-'}%</p>
            <p><strong>Excess Return:</strong> ${(backtest_results.benchmark_comparison || backtest_results).excess_return ?? backtest_results.alpha ?? '-'}%</p>
        </div>
        ` : ''}

        <!-- Full Report Section -->
        ${(final_report || raw_response) ? `
        <div style="margin-bottom: 30px; page-break-before: always;">
            <h2 style="color: #1a73e8; margin-top: 0; border-bottom: 2px solid #1a73e8; padding-bottom: 8px;">📄 Full Investment Report</h2>
            <div style="white-space: pre-wrap; font-size: 13px; line-height: 1.6;">
                ${cleanReportForPDF(final_report || raw_response)}
            </div>
        </div>
        ` : ''}

        <!-- Footer -->
        <div style="margin-top: 40px; padding-top: 20px; border-top: 2px solid #eee; text-align: center; color: #999; font-size: 11px;">
            <p>This portfolio recommendation is based on algorithmic analysis and historical data.</p>
            <p>Past performance is not indicative of future results. All investments carry risk including potential loss of principal.</p>
            <p style="margin-top: 10px;">Generated by StocksFolio | ${new Date().toISOString()}</p>
        </div>
    `;

    // PDF options
    const opt = {
        margin: [10, 10, 10, 10],
        filename: `portfolio_report_${new Date().toISOString().slice(0, 10)}.pdf`,
        image: { type: 'jpeg', quality: 0.98 },
        html2canvas: { scale: 2, useCORS: true },
        jsPDF: { unit: 'mm', format: 'a4', orientation: 'portrait' },
        pagebreak: { mode: ['avoid-all', 'css', 'legacy'] }
    };

    // Generate PDF
    html2pdf().set(opt).from(pdfContent).save();
}

// Clean report for PDF (remove JSON blocks)
function cleanReportForPDF(text) {
    if (!text) return '';
    
    // Remove JSON code blocks
    let cleaned = text.replace(/```json[\s\S]*?```/g, '');
    
    // Remove confirmation messages
    cleaned = cleaned.replace(/^I have your profile\..*?\n+/i, '');
    cleaned = cleaned.replace(/^I cannot generate.*?\n+/gi, '');
    
    // Find where the actual report starts
    const reportStart = cleaned.search(/^#\s+Portfolio|^#\s+Investment|Executive Summary/im);
    if (reportStart > 0) {
        cleaned = cleaned.substring(reportStart);
    }
    
    // Convert basic markdown to readable text
    cleaned = cleaned
        .replace(/^### (.*$)/gm, '\n$1\n')
        .replace(/^## (.*$)/gm, '\n$1\n' + '─'.repeat(40) + '\n')
        .replace(/^# (.*$)/gm, '\n$1\n' + '═'.repeat(40) + '\n')
        .replace(/\*\*(.*?)\*\*/g, '$1')
        .replace(/\*(.*?)\*/g, '$1')
        .replace(/`(.*?)`/g, '$1');
    
    // Clean up extra whitespace
    cleaned = cleaned.replace(/\n{3,}/g, '\n\n').trim();
    
    return cleaned;
}

// Export functions to global scope for HTML onclick handlers
window.generatePortfolio = generatePortfolio;
window.switchTab = switchTab;
window.resetForm = resetForm;
window.toggleAgentReasoning = toggleAgentReasoning;
window.downloadPortfolioPDF = downloadPortfolioPDF;
