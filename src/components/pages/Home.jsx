import { Link } from 'react-router-dom';

export default function Home() {
  const workingNow = [
    'Accessible route planning from a start point to a destination',
    'Route preferences that affect which graph edges are allowed',
    'Map rendering with the selected route drawn on top',
    'Backend route scoring driven by the model API',
  ];

  const placeholderItems = [
    'Profile management and saved preferences',
    'Community reviews and check-ins',
    'Verified nearby accessibility points of interest',
  ];

  return (
    <div className="page-container dashboard-page">
      <section className="hero-panel">
        <div className="hero-copy">
          <p className="eyebrow">Working now</p>
          <h1>Accessible route planning is the current working feature.</h1>
          <p className="hero-text">
            The map view is the main product surface right now. It can calculate a route,
            apply accessibility preferences, and render the resulting path on the map.
          </p>

          <div className="hero-actions">
            <Link className="cta-button primary" to="/map">
              Open working route planner
            </Link>
            <Link className="cta-button secondary" to="/profile">
              View placeholders
            </Link>
          </div>
        </div>

        <aside className="hero-summary" aria-label="Current product status">
          <div className="summary-card highlight">
            <span className="summary-label">Current focus</span>
            <strong>Route planner demo</strong>
            <p>Use the map page to test route generation, preference toggles, and route rendering.</p>
          </div>

          <div className="summary-status" role="list" aria-label="Implementation status">
            <div className="status-pill live" role="listitem">Live route planning</div>
            <div className="status-pill live" role="listitem">Live backend API</div>
            <div className="status-pill placeholder" role="listitem">Reviews placeholder</div>
            <div className="status-pill placeholder" role="listitem">Profile placeholder</div>
          </div>
        </aside>
      </section>

      <section className="dashboard-grid" aria-label="Working features and placeholders">
        <div className="dashboard-card">
          <p className="card-kicker">Live demo</p>
          <h2>What works today</h2>
          <ul className="check-list">
            {workingNow.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="dashboard-card">
          <p className="card-kicker">Placeholder areas</p>
          <h2>What is not wired yet</h2>
          <ul className="check-list">
            {placeholderItems.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>

        <div className="dashboard-card accent-card">
          <p className="card-kicker">Use this first</p>
          <h2>Open the map to test the real flow</h2>
          <p>
            Start on the map page if you want to evaluate the actual working feature set. The
            profile page is intentionally a placeholder for future work.
          </p>
          <Link className="text-link" to="/map">
            Go to route planner
          </Link>
        </div>
      </section>
    </div>
  );
}
