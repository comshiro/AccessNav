/**
 * User Service
 * Handles user preferences stored in Firestore, with localStorage fallback.
 */

import { doc, getDoc, setDoc } from 'firebase/firestore';
import { auth, db } from './firebase';

const DEFAULT_PREFERENCES = {
  colorBlind: false,
  dyslexia: false,
  mobility: {
    wheelchairAccessible: false,
    avoidStairs: false,
    needsRamps: false,
    needsElevators: false,
  },
  vision: {
    audioDescriptions: false,
    highContrast: false,
    screenReader: false,
  },
  cognitive: {
    simplifiedNavigation: false,
    reducedMotion: false,
  },
  hearing: {
    visualAlerts: false,
  },
  transport: {
    publicTransport: false,
    walking: false,
    wheelchair: false,
    cycling: false,
  },
};

function prefsToFlat(preferences) {
  return {
    avoidStairs: preferences.mobility?.avoidStairs ?? false,
    preferRamps: preferences.mobility?.needsRamps ?? false,
    stepFreeOnly: preferences.mobility?.wheelchairAccessible ?? false,
    preferTransit: preferences.transport?.publicTransport ?? false,
    highContrast: preferences.vision?.highContrast ?? false,
    dyslexiaFont: preferences.dyslexia ?? false,
    reducedMotion: preferences.cognitive?.reducedMotion ?? false,
    audioDescriptions: preferences.vision?.audioDescriptions ?? false,
  };
}

function applyFlatPrefs(flat) {
  try {
    const existing = JSON.parse(localStorage.getItem('accessnav_prefs') || '{}');
    const nextPrefs = { ...existing, ...flat };

    // Keep storage clean: remove dyslexia flag when disabled.
    if (flat.dyslexiaFont === false) {
      delete nextPrefs.dyslexiaFont;
    }

    localStorage.setItem('accessnav_prefs', JSON.stringify(nextPrefs));
  } catch {}
  if (flat.dyslexiaFont !== undefined) {
    document.body.classList.toggle('dyslexia-mode', flat.dyslexiaFont);
  }
}

/**
 * Save user accessibility preferences to Firestore (and localStorage as fallback)
 */
export async function saveUserPreferences(preferences) {
  const saved = { ...preferences, updatedAt: new Date().toISOString() };

  // Always update localStorage flat prefs for immediate UI effect
  applyFlatPrefs(prefsToFlat(preferences));

  const user = auth.currentUser;
  if (user) {
    await setDoc(doc(db, 'users', user.uid, 'data', 'preferences'), saved, { merge: true });
  }

  return saved;
}

/**
 * Get user accessibility preferences from Firestore (or localStorage fallback)
 */
export async function getUserPreferences() {
  const user = auth.currentUser;
  if (user) {
    const snap = await getDoc(doc(db, 'users', user.uid, 'data', 'preferences'));
    if (snap.exists()) {
      const data = snap.data();
      applyFlatPrefs(prefsToFlat(data));
      return data;
    }
  }

  // No authenticated user — return defaults
  return DEFAULT_PREFERENCES;
}

