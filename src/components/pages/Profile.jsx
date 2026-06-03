export default function Profile() {
  return (
    <div className="page-container">
      <header className="page-header">
        <h1>Profile Placeholder</h1>
        <p>This page is intentionally reserved for future saved settings and community features.</p>
      </header>
      
      <div className="profile-content">
        <section className="profile-section">
          <h2>Not connected yet</h2>
          <p>The items below are UI placeholders only. The working route preferences currently live on the map page.</p>
          <ul>
            <li>Avoid stairs</li>
            <li>Prefer public transport</li>
            <li>Wide pathways required</li>
            <li>Rest stops needed</li>
          </ul>
        </section>
        
        <section className="profile-section">
          <h2>Future community section</h2>
          <p>Saved reviews, check-ins, and account-level preferences will go here later.</p>
        </section>
      </div>
    </div>
  );
}
