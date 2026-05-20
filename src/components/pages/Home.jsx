import { Link } from 'react-router-dom';

export default function Home() {
  const routeChecks = [
    'Avoid stairs and steep slopes',
    'Prefer ramps, elevators, and curb cuts',
    'Use accessible transit when available',
    'Surface alerts from community reviews',
  ];

  const statusCards = [
    { label: 'Accessible routes', value: '12', detail: 'Ready to review in your area' },
    { label: 'Recent check-ins', value: '4', detail: 'Verified by the community' },
    { label: 'Warnings', value: '2', detail: 'Potential barriers nearby' },
  ];

  return (
    <div className="page-container dashboard-page">
      <section className="hero-panel">
        <div className="hero-copy">
          <p className="eyebrow">Accessible navigation</p>
          <h1>Plan routes that fit the way you move through the city.</h1>
          <p className="hero-text">
            AccessNav blends community accessibility data, map context, and your own preferences
            to help you choose a safer, shorter, more usable path.
          </p>

          <div className="hero-actions">
            <Link className="cta-button primary" to="/map">
              Open map
            </Link>
            <Link className="cta-button secondary" to="/profile">
              Review preferences
            </Link>
          </div>
        </div>

        <aside className="hero-summary" aria-label="Current route summary">
          <div className="summary-card highlight">
            <span className="summary-label">Current plan</span>
            <strong>Accessible commute to Downtown Library</strong>
            <p>Shortest safe route with ramps and elevator access preferred.</p>
          </div>

          <div className="summary-stats" role="list" aria-label="Route status">
            {statusCards.map((item) => (
              <div className="summary-stat" role="listitem" key={item.label}>
                <span className="stat-value">{item.value}</span>
                <span className="stat-label">{item.label}</span>
                <small>{item.detail}</small>
              </div>
            ))}
          </div>
        </aside>
      </section>

      <section className="dashboard-grid" aria-label="Quick actions and route checks">
        <div className="dashboard-card">
          <p className="card-kicker">Quick start</p>
          <h2>Start planning in two steps</h2>
          <ol className="step-list">
            <li>Pick your accessibility preferences.</li>
            <li>Choose a destination and review the safest route.</li>
          </ol>
        </div>

        <div className="dashboard-card">
          <p className="card-kicker">What the route engine checks</p>
          <h2>Accessibility filters for every segment</h2>
          <ul className="check-list">
            {routeChecks.map((check) => (
              <li key={check}>{check}</li>
            ))}
          </ul>
        </div>

        <div className="dashboard-card accent-card">
          <p className="card-kicker">Next action</p>
          <h2>Open the map to test a real route</h2>
          <p>
            The map view will become the main working surface for route selection, barrier alerts,
            and accessible path calculation.
          </p>
          <Link className="text-link" to="/map">
            Go to map view
          </Link>
        </div>
      </section>
    </div>
  );
}
