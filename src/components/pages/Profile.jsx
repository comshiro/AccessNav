import { useState, useEffect } from 'react';
import { useNavigate } from 'react-router-dom';
import { auth } from '../../services/firebase';
import { signOut } from '../../services/authService';
import { getUserPreferences, saveUserPreferences } from '../../services/userService';
import './Profile.css';

const defaultPrefs = {
  avoidStairs: true,
  preferRamps: true,
  stepFreeOnly: false,
  preferTransit: false,
  highContrast: false,
  dyslexiaFont: false,
  reducedMotion: false,
  audioDescriptions: false,
};

function flatPrefsFromFirestore(data) {
  return {
    avoidStairs: data.mobility?.avoidStairs ?? false,
    preferRamps: data.mobility?.needsRamps ?? false,
    stepFreeOnly: data.mobility?.wheelchairAccessible ?? false,
    preferTransit: data.transport?.publicTransport ?? false,
    highContrast: data.vision?.highContrast ?? false,
    dyslexiaFont: data.dyslexia ?? false,
    reducedMotion: data.cognitive?.reducedMotion ?? false,
    audioDescriptions: data.vision?.audioDescriptions ?? false,
  };
}

export default function Profile() {
  const navigate = useNavigate();
  const firebaseUser = auth.currentUser;
  const user = firebaseUser
    ? { name: firebaseUser.displayName || firebaseUser.email?.split('@')[0], email: firebaseUser.email }
    : null;

  const [prefs, setPrefs] = useState(defaultPrefs);
  const [saved, setSaved] = useState(false);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    getUserPreferences().then(data => {
      const flat = data.mobility !== undefined ? flatPrefsFromFirestore(data) : { ...defaultPrefs, ...data };
      setPrefs(p => ({ ...p, ...flat }));
    }).finally(() => setLoading(false));
  }, []);

  const toggle = (key) => setPrefs(p => {
    const next = { ...p, [key]: !p[key] };
    console.info('[Profile] Toggle preference', { key, nextValue: next[key] });
    if (key === 'dyslexiaFont') {
      document.body.classList.toggle('dyslexia-mode', next.dyslexiaFont);
      try {
        const existing = JSON.parse(localStorage.getItem('accessnav_prefs') || '{}');
        if (next.dyslexiaFont) {
          localStorage.setItem('accessnav_prefs', JSON.stringify({ ...existing, dyslexiaFont: true }));
        } else {
          delete existing.dyslexiaFont;
          localStorage.setItem('accessnav_prefs', JSON.stringify(existing));
        }
      } catch {}
    }
    return next;
  });

  const handleSave = async () => {
    console.info('[Profile] Saving preferences');
    await saveUserPreferences({
      dyslexia: prefs.dyslexiaFont,
      mobility: {
        avoidStairs: prefs.avoidStairs,
        needsRamps: prefs.preferRamps,
        wheelchairAccessible: prefs.stepFreeOnly,
      },
      transport: { publicTransport: prefs.preferTransit },
      vision: { highContrast: prefs.highContrast, audioDescriptions: prefs.audioDescriptions },
      cognitive: { reducedMotion: prefs.reducedMotion },
    });
    setSaved(true);
    setTimeout(() => setSaved(false), 2000);
  };

  const handleSignOut = async () => {
    console.info('[Profile] Sign out');
    await signOut();
    navigate('/');
  };

  if (loading) return <div className="profile-page" aria-busy="true">Loading preferences...</div>;

  return (
    <div className="profile-page">
      <header className="profile-header">
        <div className="profile-avatar" aria-hidden="true">
          {user?.name ? user.name[0].toUpperCase() : '?'}
        </div>
        <div className="profile-identity">
          <h1>{user?.name || 'Guest'}</h1>
          <p>{user?.email || 'Not signed in'}</p>
        </div>
      </header>

      <section className="profile-section" aria-labelledby="mobility-heading">
        <h2 id="mobility-heading">Mobility preferences</h2>
        <div className="pref-list">
          {[
            { key: 'avoidStairs', label: 'Avoid stairs', desc: 'Routes will never include stairs' },
            { key: 'preferRamps', label: 'Prefer ramps', desc: 'Choose ramps over steps where both exist' },
            { key: 'stepFreeOnly', label: 'Step-free only', desc: 'Strictly excludes any steps or curbs' },
            { key: 'preferTransit', label: 'Prefer public transit', desc: 'Favour buses and trains with accessible stops' },
          ].map(({ key, label, desc }) => (
            <label key={key} className="pref-row" htmlFor={`pref-${key}`}>
              <div className="pref-text">
                <span className="pref-label">{label}</span>
                <span className="pref-desc">{desc}</span>
              </div>
              <input
                type="checkbox"
                id={`pref-${key}`}
                role="switch"
                aria-checked={prefs[key]}
                checked={prefs[key]}
                onChange={() => toggle(key)}
                className="pref-toggle"
              />
            </label>
          ))}
        </div>
      </section>

      <section className="profile-section" aria-labelledby="display-heading">
        <h2 id="display-heading">Display &amp; accessibility</h2>
        <div className="pref-list">
          {[
            { key: 'highContrast', label: 'High contrast', desc: 'Increases colour contrast throughout the app' },
            { key: 'dyslexiaFont', label: 'Dyslexia-friendly font', desc: 'Uses OpenDyslexic typeface' },
            { key: 'reducedMotion', label: 'Reduce motion', desc: 'Disables animations and transitions' },
            { key: 'audioDescriptions', label: 'Audio descriptions', desc: 'Announces map events via screen reader' },
          ].map(({ key, label, desc }) => (
            <label key={key} className="pref-row" htmlFor={`pref-${key}`}>
              <div className="pref-text">
                <span className="pref-label">{label}</span>
                <span className="pref-desc">{desc}</span>
              </div>
              <input
                type="checkbox"
                id={`pref-${key}`}
                role="switch"
                aria-checked={prefs[key]}
                checked={prefs[key]}
                onChange={() => toggle(key)}
                className="pref-toggle"
              />
            </label>
          ))}
        </div>
      </section>

      <div className="profile-actions">
        <button className="btn-save" onClick={handleSave} aria-live="polite">
          {saved ? 'Saved ✓' : 'Save preferences'}
        </button>
        <button className="btn-signout" onClick={handleSignOut}>
          Sign out
        </button>
      </div>
    </div>
  );
}

