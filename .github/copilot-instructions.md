# AccessNav - AI Coding Instructions

## Project Overview
AccessNav is a navigation web app helping disabled users navigate local infrastructure with personalized routing, community accessibility reviews, and real-time guidance. 

**MVP Focus (3 months)**: User profiles, accessible route planning with mapping API, location reviews system, and core accessibility features. See `docs/PROJECT_SCOPE.md` for full roadmap.

**Key User Needs**: Route preferences (avoid stairs, prefer transit), accessibility reviews (parking, ramps, restrooms, service attitude), check-ins to confirm recent accessibility, and WCAG 2.1 AA compliance.

**Tech Stack**: React 18 + Vite, React Router, OpenStreetMap + Leaflet.js, OSRM/GraphHopper routing

## Project Structure
```
src/
├── components/
│   ├── pages/
│   │   ├── Welcome.jsx         # Onboarding carousel
│   │   ├── SignIn.jsx          # Authentication
│   │   ├── Onboarding.jsx      # Accessibility preferences setup
│   │   ├── EmergencySetup.jsx  # Emergency contact & medical info
│   │   ├── Home.jsx            # Main dashboard
│   │   ├── Map.jsx             # Map view (Leaflet integration)
│   │   └── Profile.jsx         # User profile & settings
│   ├── Navigation.jsx          # Top navigation bar
│   └── ...                     # Other UI components
├── neural-network/              # ML models (backend API)
├── services/                    # API clients, mapping, geolocation
├── utils/                       # Helpers, validators, accessibility utilities
└── styles/                      # CSS files
```
See `docs/FOLDER_STRUCTURE.md` for detailed guidelines.

## Critical Rules

### Accessibility First
1. **Every interactive element must be keyboard accessible** - Test with Tab, Enter, Space, Arrow keys
2. **All images/icons require meaningful alt text** - Describe function, not appearance
3. **Use semantic HTML** - `<button>` for buttons, `<nav>` for navigation, proper heading hierarchy
4. **Include ARIA labels** - For dynamic content, custom controls, and state changes
5. **Maintain 4.5:1 contrast ratio minimum** - For all text and interactive elements
6. **Never use color alone** - Always pair with text, icons, or patterns

### Code Organization
- **Components go in `src/components/`** - Create subfolder if component has multiple files
- **Neural network code stays isolated in `src/neural-network/`** - Keep ML logic separate from UI
- **Shared utilities in `src/utils/`** - Especially accessibility helpers
- **No inline styles** - Use `src/styles/` for CSS

### Neural Network Integration (Backend API)
- **YOLOv8 segmentation model** in `src/neural-network/` analyzes Street View images
- Detects: sidewalks, obstacles, curb ramps, surface defects
- Python/PyTorch training environment (isolated from web app)
- Future: Deploy as FastAPI/Flask backend API
- Keep training/inference code separate from UI until deployment strategy is finalized
- **Mapping**: OpenStreetMap with Leaflet.js - tile server configuration in environment variables
- **Routing**: OSRM or GraphHopper for accessible route calculation
- **Geolocation**: Request permissions properly, handle denied permissions gracefully
- **OSM Data**: Query Overpass API for accessibility tags (wheelchair=yes, ramp=yes, etc.)
- **Database**: Structure reviews with location metadata, OSM IDs, timestamps, and user ratings
- **ML Backend**: FastAPI service for image analysis (see `docs/ML_BACKEND_INTEGRATION.md`)
- Keep API calls in `src/services/`, never in components directly

### Development Practices
- **Test with actual assistive technologies** - Not just automated tools
- **Announce dynamic changes** - Use ARIA live regions for status updates
- **Provide skip links** - For navigation and repeated content
- **Support browser zoom** - Test at 200% zoom minimum
- **Respect prefers-reduced-motion** - No animations for users who request it

## Common Patterns

### Onboarding Flow
User journey: Welcome → Sign In → Preferences → Emergency Setup → Main App
- Progress indicators for multi-step forms
- "Skip" / "Remind me later" options on all onboarding screens
- Persist user preferences in local storage or backend

### Component Structure
```javascript
// Always include accessibility attributes
<button 
  aria-label="Navigate to home"
  onClick={handleClick}
  onKeyDown={handleKeyboard}
>
  Home
</button>

// Form inputs with proper labels
<div className="form-group">
  <label htmlFor="email">Email</label>
  <input
    type="email"
    id="email"
    aria-required="true"
    placeholder="your@email.com"
  />
</div>

// Tab navigation
<div role="tablist">
  <button
    role="tab"
    aria-selected={isActive}
    aria-controls="panel-id"
  >
    Tab Label
  </button>
</div>
```

### Focus Management
- Manage focus after route changes
- Trap focus in modals/dialogs
- Provide visible focus indicators

### Screen Reader Support
- Use `aria-live` for dynamic updates
- Provide `aria-describedby` for additional context
- Use `role` attributes when semantic HTML isn't sufficient

## Testing Requirements
- Test with keyboard only (no mouse)
- Test with screen reader (NVDA on Windows, VoiceOver on Mac)
- Run automated accessibility tests
- Test with browser zoom at 200%
- Test with reduced motion enabled

## File Naming
- Components: PascalCase (e.g., `NavigationButton.jsx`)
- Utilities: camelCase (e.g., `focusManager.js`)
- Neural network: kebab-case (e.g., `model-loader.js`)
- Tests: `*.test.js` or `*.spec.js`

## When Adding New Features
1. Consider accessibility impact first
2. Add keyboard navigation support
3. Include ARIA attributes
4. Test with assistive technologies
5. Document any non-obvious accessibility decisions

---
**Remember**: This app serves users with disabilities. Accessibility isn't a feature—it's the foundation.
