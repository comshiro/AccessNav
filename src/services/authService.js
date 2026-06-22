/**
 * Authentication Service
 * Uses Firebase Authentication for email/password and Google sign-in.
 */

import {
  signInWithPopup,
  signInWithEmailAndPassword,
  createUserWithEmailAndPassword,
  updateProfile,
  signOut as firebaseSignOut,
} from 'firebase/auth';
import { auth, googleProvider } from './firebase';

function sanitizeUser(firebaseUser) {
  return {
    id: firebaseUser.uid,
    email: firebaseUser.email,
    name: firebaseUser.displayName || firebaseUser.email.split('@')[0],
    provider: firebaseUser.providerData[0]?.providerId || 'email',
    token: firebaseUser.accessToken || null,
    createdAt: firebaseUser.metadata?.creationTime || new Date().toISOString(),
  };
}

/**
 * Sign in with Google OAuth popup
 */
export async function signInWithGoogle() {
  const result = await signInWithPopup(auth, googleProvider);
  return sanitizeUser(result.user);
}

/**
 * Sign in with email and password
 */
export async function signInWithEmail(email, password) {
  if (!email || !password) throw new Error('Email and password are required');
  const result = await signInWithEmailAndPassword(auth, email.trim().toLowerCase(), password);
  return sanitizeUser(result.user);
}

/**
 * Sign up with email and password
 */
export async function signUpWithEmail(email, password, confirmPassword) {
  if (!email || !password) throw new Error('Email and password are required');
  if (password !== confirmPassword) throw new Error('Passwords do not match');
  if (password.length < 6) throw new Error('Password must be at least 6 characters');

  const result = await createUserWithEmailAndPassword(auth, email.trim().toLowerCase(), password);

  // Set display name from email prefix
  const name = email.split('@')[0];
  await updateProfile(result.user, { displayName: name });

  return sanitizeUser(result.user);
}

/**
 * Sign out current user
 */
export async function signOut() {
  await firebaseSignOut(auth);
}

