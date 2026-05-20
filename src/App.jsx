import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Navigation from './components/Navigation';
import Welcome from './components/pages/Welcome';
import SignIn from './components/pages/SignIn';
import Onboarding from './components/pages/Onboarding';
import EmergencySetup from './components/pages/EmergencySetup';
import Home from './components/pages/Home';
import Map from './components/pages/Map';
import Profile from './components/pages/Profile';
import NotFound from './components/pages/NotFound';
import './styles/App.css';

function MainLayout({ children }) {
  return (
    <div className="app">
      <a className="skip-link" href="#main-content">Skip to main content</a>
      <Navigation />
      <main id="main-content" className="main-content">
        {children}
      </main>
    </div>
  );
}

function App() {
  return (
    <Router>
      <Routes>
        {/* Onboarding flow - no navigation */}
        <Route path="/welcome" element={<Welcome />} />
        <Route path="/signin" element={<SignIn />} />
        <Route path="/onboarding" element={<Onboarding />} />
        <Route path="/emergency-setup" element={<EmergencySetup />} />
        
        {/* Main app - with navigation */}
                <Route path="/" element={<MainLayout><Home /></MainLayout>} />
                <Route path="/map" element={<MainLayout><Map /></MainLayout>} />
                <Route path="/profile" element={<MainLayout><Profile /></MainLayout>} />
        
        {/* 404 - catch all */}
        <Route path="*" element={<NotFound />} />
      </Routes>
    </Router>
  );
}

export default App;
