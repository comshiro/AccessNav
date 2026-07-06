import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { saveUserPreferences } from '../../services/userService';
import './Onboarding.css';

export default function Onboarding() {
  const [currentStep, setCurrentStep] = useState(0);
  const [preferences, setPreferences] = useState({
    colorBlind: false,
    dyslexia: false,
    mobility: {
      wheelchairAccessible: false,
      avoidStairs: false,
      needsRamps: false,
      needsElevators: false
    },
    vision: {
      audioDescriptions: false,
      highContrast: false,
      screenReader: false
    },
    cognitive: {
      simplifiedNavigation: false,
      reducedMotion: false
    },
    hearing: {
      visualAlerts: false
    },
    transport: {
      publicTransport: false,
      walking: false,
      wheelchair: false,
      cycling: false
    }
  });

  const navigate = useNavigate();

  const steps = [
    {
      title: "Visual Accessibility",
      subtitle: "Color blindness and dyslexia support",
      type: "visual-basic"
    },
    {
      title: "Mobility Needs",
      subtitle: "Wheelchair accessible routes, avoid stairs",
      type: "mobility"
    },
    {
      title: "Vision Support",
      subtitle: "Audio descriptions and high-contrast mode",
      type: "vision"
    },
    {
      title: "Cognitive Support",
      subtitle: "Simplified navigation and reduced motion",
      type: "cognitive"
    },
    {
      title: "Hearing Support",
      subtitle: "Visual alerts for audio cues",
      type: "hearing"
    },
    {
      title: "Preferred Transport",
      subtitle: "Select your preferred modes of transport",
      type: "transport"
    }
  ];

  const handleNext = async () => {
    console.info('[Onboarding] Next clicked', { step: currentStep, type: steps[currentStep].type });
    if (currentStep < steps.length - 1) {
      setCurrentStep(currentStep + 1);
    } else {
      // Save preferences before navigating
      try {
        await saveUserPreferences(preferences);
        console.info('[Onboarding] Preferences saved, navigating to dashboard');
        navigate('/dashboard');
      } catch (error) {
        console.error('Error saving preferences:', error);
        console.info('[Onboarding] Save failed, navigating anyway', { message: error?.message });
        navigate('/dashboard');
      }
    }
  };

  const handleSkip = async () => {
    console.info('[Onboarding] Skip clicked at step', currentStep);
    // Save selected preferences
    try {
      await saveUserPreferences(preferences);
    } catch (error) {
      console.error('Error saving preferences:', error);
      console.info('[Onboarding] Skip-save failed', { message: error?.message });
    }
    navigate('/dashboard');
  };

  const handleToggle = (category, field) => {
    console.info('[Onboarding] Toggle preference', { category: category || 'root', field });
    if (category) {
      setPreferences(prev => ({
        ...prev,
        [category]: {
          ...prev[category],
          [field]: !prev[category][field]
        }
      }));
    } else {
      setPreferences(prev => {
        const next = { ...prev, [field]: !prev[field] };
        // Live-preview dyslexia font during onboarding
        if (field === 'dyslexia') {
          document.body.classList.toggle('dyslexia-mode', next.dyslexia);
          try {
            const existing = JSON.parse(localStorage.getItem('accessnav_prefs') || '{}');
            if (next.dyslexia) {
              localStorage.setItem('accessnav_prefs', JSON.stringify({ ...existing, dyslexiaFont: true }));
            } else {
              delete existing.dyslexiaFont;
              localStorage.setItem('accessnav_prefs', JSON.stringify(existing));
            }
          } catch {}
        }
        return next;
      });
    }
  };

  const renderStepContent = () => {
    const step = steps[currentStep];

    switch (step.type) {
      case 'visual-basic':
        return (
          <div className="preferences-grid" role="group" aria-labelledby="step-heading">
            <label className="preference-card">
              <input
                type="checkbox"
                aria-labelledby="lbl-colorblind"
                aria-describedby="desc-colorblind"
                checked={preferences.colorBlind}
                onChange={() => handleToggle(null, 'colorBlind')}
              />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">🎨</span>
                <div>
                  <h3 id="lbl-colorblind">Color Blind Mode</h3>
                  <p id="desc-colorblind">High contrast colors and patterns</p>
                </div>
              </div>
            </label>

            <label className="preference-card">
              <input
                type="checkbox"
                aria-labelledby="lbl-dyslexia"
                aria-describedby="desc-dyslexia"
                checked={preferences.dyslexia}
                onChange={() => handleToggle(null, 'dyslexia')}
              />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">📖</span>
                <div>
                  <h3 id="lbl-dyslexia">Dyslexia Support</h3>
                  <p id="desc-dyslexia">Dyslexia-friendly fonts and spacing</p>
                </div>
              </div>
            </label>
          </div>
        );

      case 'mobility':
        return (
          <div className="preferences-grid" role="group" aria-labelledby="step-heading">
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-wheelchair" aria-describedby="desc-wheelchair"
                checked={preferences.mobility.wheelchairAccessible}
                onChange={() => handleToggle('mobility', 'wheelchairAccessible')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">♿</span>
                <div><h3 id="lbl-wheelchair">Wheelchair Accessible</h3><p id="desc-wheelchair">Routes with wheelchair access</p></div>
              </div>
            </label>
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-stairs" aria-describedby="desc-stairs"
                checked={preferences.mobility.avoidStairs}
                onChange={() => handleToggle('mobility', 'avoidStairs')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">🚫</span>
                <div><h3 id="lbl-stairs">Avoid Stairs</h3><p id="desc-stairs">No stairs in route planning</p></div>
              </div>
            </label>
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-ramps" aria-describedby="desc-ramps"
                checked={preferences.mobility.needsRamps}
                onChange={() => handleToggle('mobility', 'needsRamps')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">📐</span>
                <div><h3 id="lbl-ramps">Prefer Ramps</h3><p id="desc-ramps">Routes with ramps available</p></div>
              </div>
            </label>
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-elevators" aria-describedby="desc-elevators"
                checked={preferences.mobility.needsElevators}
                onChange={() => handleToggle('mobility', 'needsElevators')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">🛗</span>
                <div><h3 id="lbl-elevators">Need Elevators</h3><p id="desc-elevators">Routes with elevator access</p></div>
              </div>
            </label>
          </div>
        );

      case 'vision':
        return (
          <div className="preferences-grid" role="group" aria-labelledby="step-heading">
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-audio" aria-describedby="desc-audio"
                checked={preferences.vision.audioDescriptions}
                onChange={() => handleToggle('vision', 'audioDescriptions')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">🔊</span>
                <div><h3 id="lbl-audio">Audio Descriptions</h3><p id="desc-audio">Spoken directions and alerts</p></div>
              </div>
            </label>
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-contrast" aria-describedby="desc-contrast"
                checked={preferences.vision.highContrast}
                onChange={() => handleToggle('vision', 'highContrast')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">◐</span>
                <div><h3 id="lbl-contrast">High Contrast Mode</h3><p id="desc-contrast">Enhanced visual contrast</p></div>
              </div>
            </label>
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-sr" aria-describedby="desc-sr"
                checked={preferences.vision.screenReader}
                onChange={() => handleToggle('vision', 'screenReader')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">👁️</span>
                <div><h3 id="lbl-sr">Screen Reader Optimized</h3><p id="desc-sr">Enhanced screen reader support</p></div>
              </div>
            </label>
          </div>
        );

      case 'cognitive':
        return (
          <div className="preferences-grid" role="group" aria-labelledby="step-heading">
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-simple" aria-describedby="desc-simple"
                checked={preferences.cognitive.simplifiedNavigation}
                onChange={() => handleToggle('cognitive', 'simplifiedNavigation')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">🧩</span>
                <div><h3 id="lbl-simple">Simplified Navigation</h3><p id="desc-simple">Clearer, simpler directions</p></div>
              </div>
            </label>
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-motion" aria-describedby="desc-motion"
                checked={preferences.cognitive.reducedMotion}
                onChange={() => handleToggle('cognitive', 'reducedMotion')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">⏸️</span>
                <div><h3 id="lbl-motion">Reduced Motion</h3><p id="desc-motion">Minimize animations and transitions</p></div>
              </div>
            </label>
          </div>
        );

      case 'hearing':
        return (
          <div className="preferences-grid" role="group" aria-labelledby="step-heading">
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-visual-alerts" aria-describedby="desc-visual-alerts"
                checked={preferences.hearing.visualAlerts}
                onChange={() => handleToggle('hearing', 'visualAlerts')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">💡</span>
                <div><h3 id="lbl-visual-alerts">Visual Alerts</h3><p id="desc-visual-alerts">Visual notifications for audio cues</p></div>
              </div>
            </label>
          </div>
        );

      case 'transport':
        return (
          <div className="preferences-grid" role="group" aria-labelledby="step-heading">
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-transit" aria-describedby="desc-transit"
                checked={preferences.transport.publicTransport}
                onChange={() => handleToggle('transport', 'publicTransport')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">🚇</span>
                <div><h3 id="lbl-transit">Public Transport</h3><p id="desc-transit">Prefer buses, trains, trams</p></div>
              </div>
            </label>
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-walking" aria-describedby="desc-walking"
                checked={preferences.transport.walking}
                onChange={() => handleToggle('transport', 'walking')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">🚶</span>
                <div><h3 id="lbl-walking">Walking</h3><p id="desc-walking">Accessible walking routes</p></div>
              </div>
            </label>
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-wc-transit" aria-describedby="desc-wc-transit"
                checked={preferences.transport.wheelchair}
                onChange={() => handleToggle('transport', 'wheelchair')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">♿</span>
                <div><h3 id="lbl-wc-transit">Wheelchair</h3><p id="desc-wc-transit">Wheelchair-accessible transit</p></div>
              </div>
            </label>
            <label className="preference-card">
              <input type="checkbox" aria-labelledby="lbl-cycling" aria-describedby="desc-cycling"
                checked={preferences.transport.cycling}
                onChange={() => handleToggle('transport', 'cycling')} />
              <div className="preference-content">
                <span className="preference-icon" aria-hidden="true">🚲</span>
                <div><h3 id="lbl-cycling">Cycling</h3><p id="desc-cycling">Bike-friendly accessible routes</p></div>
              </div>
            </label>
          </div>
        );

      default:
        return null;
    }
  };

  const progress = ((currentStep + 1) / steps.length) * 100;

  return (
    <div className="onboarding-container">
      <div className="onboarding-card">
        <div className="onboarding-header">
          <h1>Customize Your Experience</h1>
          <p>{steps[currentStep].subtitle}</p>
        </div>

        <div className="progress-bar" role="progressbar" aria-valuenow={currentStep + 1} aria-valuemin={1} aria-valuemax={steps.length} aria-label="Onboarding progress">
          <div className="progress-fill" style={{ width: `${progress}%` }} />
          <span className="progress-text" aria-live="polite">
            Step {currentStep + 1} of {steps.length}
          </span>
        </div>

        <div className="step-content">
          <h2 id="step-heading">{steps[currentStep].title}</h2>
          <div aria-live="polite" aria-atomic="true" className="sr-only">{steps[currentStep].title}: {steps[currentStep].subtitle}</div>
          {renderStepContent()}
        </div>

        <div className="onboarding-controls">
          <button
            onClick={handleSkip}
            className="btn-text"
            aria-label="Skip this step"
          >
            Remind me later
          </button>
          
          <button
            onClick={handleNext}
            className="btn-primary"
            aria-label={currentStep === steps.length - 1 ? "Continue to emergency setup" : "Next step"}
          >
            {currentStep === steps.length - 1 ? "Continue" : "Next"}
          </button>
        </div>
      </div>
    </div>
  );
}
