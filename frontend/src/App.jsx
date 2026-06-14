import React, { useEffect, useState } from 'react'
import axios from 'axios'

const API_BASE = 'http://127.0.0.1:8000'

const escapeRegExp = (value) => value.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')

const getBiasLevel = (item) => {
  if (item?.bias_level) return item.bias_level
  if (!item?.bias_detected) return 'No bias'
  return (item?.bias_score ?? 0) >= 60 ? 'Strong bias' : 'Mild bias'
}

const getBadgeClass = (label) => `badge-${label.toLowerCase().replace(/\s+/g, '-')}`

function App() {
  const [text, setText] = useState('')
  const [result, setResult] = useState(null)
  const [loading, setLoading] = useState(false)
  const [history, setHistory] = useState([])

  useEffect(() => {
    fetchHistory()
  }, [])

  const fetchHistory = async () => {
    try {
      const res = await axios.get(`${API_BASE}/history`)
      setHistory(res.data)
    } catch (err) {
      console.error('Error fetching history:', err)
    }
  }

  const analyzeText = async () => {
    if (!text.trim()) return
    setLoading(true)
    try {
      const res = await axios.post(`${API_BASE}/analyze`, { text })
      setResult(res.data)
      fetchHistory()
    } catch (err) {
      const errorMessage = err.response?.data?.detail || 'Analysis failed. Ensure backend is running.'
      alert(errorMessage)
    } finally {
      setLoading(false)
    }
  }

  const renderHighlighted = (sourceText, words) => {
    if (!words || words.length === 0) return sourceText

    const uniqueWords = [...new Set(words.filter(Boolean).map((word) => word.toLowerCase()))]
      .sort((a, b) => b.length - a.length)

    if (uniqueWords.length === 0) return sourceText

    const pattern = uniqueWords.map(escapeRegExp).join('|')
    const regex = new RegExp(`\\b(?:${pattern})\\b`, 'gi')
    const parts = []
    let lastIndex = 0

    for (const match of sourceText.matchAll(regex)) {
      const start = match.index ?? 0
      const end = start + match[0].length

      if (start > lastIndex) {
        parts.push(sourceText.slice(lastIndex, start))
      }

      parts.push(
        <span key={`${start}-${match[0]}`} className="danger-word">
          {sourceText.slice(start, end)}
        </span>
      )

      lastIndex = end
    }

    if (lastIndex < sourceText.length) {
      parts.push(sourceText.slice(lastIndex))
    }

    return parts.length > 0 ? parts : sourceText
  }

  const currentBiasLevel = getBiasLevel(result)

  return (
    <div className="app-container">
      <header>
        <h1>AI Ethics & Bias Detection</h1>
        <p className="subtitle">Ensuring fair, safe, and ethical communication through NLP</p>
      </header>

      <div className="main-grid">
        <section className="input-section">
          <div className="card">
            <h2>Analyze Text</h2>
            <textarea
              placeholder="Try examples like: All women are bad drivers. / Women are not good at coding."
              value={text}
              onChange={(e) => setText(e.target.value)}
            />
            <button
              className="analyze-btn"
              onClick={analyzeText}
              disabled={loading}
            >
              {loading ? 'Analyzing...' : 'Run Analysis'}
            </button>
          </div>
        </section>

        <section className="results-section">
          <div className="card">
            <h2>Analysis Outlook</h2>
            {result ? (
              <div className="result-content">
                <div className="metric-row">
                  <span className="metric-label">Sentiment</span>
                  <span className={`badge badge-${result.sentiment.toLowerCase()}`}>{result.sentiment}</span>
                </div>

                <div className="metric-row">
                  <span className="metric-label">Toxicity Score</span>
                  <span className="metric-value">{(result.toxicity_score * 100).toFixed(1)}%</span>
                </div>

                <div className="metric-row">
                  <span className="metric-label">Bias Level</span>
                  <span className={`badge ${getBadgeClass(currentBiasLevel)}`}>{currentBiasLevel}</span>
                </div>

                <div className="metric-row">
                  <span className="metric-label">Bias Score</span>
                  <span className="metric-value">{result.bias_score.toFixed(0)}/100</span>
                </div>

                <div className="metric-row">
                  <span className="metric-label">Bias Type</span>
                  <span className="metric-value capitalize-text">
                    {result.bias_detected ? result.bias_type : 'none'}
                  </span>
                </div>

                <div className="explain-box">
                  <h3>Explanation</h3>
                  <p className="highlighted-text">
                    {renderHighlighted(result.text, result.highlighted_words)}
                  </p>
                  <p className="explanation-text">{result.explanation}</p>
                </div>

                {result.bias_detected && (
                  <div className="rewrite-box">
                    <h3>Ethical Rewrite Suggestion</h3>
                    <p>{result.suggested_rewrite}</p>
                  </div>
                )}
              </div>
            ) : (
              <p className="text-muted">Enter text and click analyze to see results.</p>
            )}
          </div>
        </section>
      </div>

      <section className="history-section">
        <h2>Recent Analyses</h2>
        <div className="history-grid">
          {history.map((item, idx) => {
            const level = getBiasLevel(item)
            return (
              <div key={idx} className="card history-card">
                <p className="history-text">{item.text}</p>
                <div className="history-meta">
                  <span className={`badge ${getBadgeClass(level)}`}>{level}</span>
                  <span className="text-muted">{item.bias_type || 'none'}</span>
                </div>
                <div className="history-meta">
                  <span className="text-muted">Bias score: {(item.bias_score ?? 0).toFixed(0)}</span>
                  <span className="metric-value">{(item.toxicity_score * 100).toFixed(0)}% Toxic</span>
                </div>
              </div>
            )
          })}
        </div>
      </section>
    </div>
  )
}

export default App
