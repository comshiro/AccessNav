import React, { useState, useEffect } from 'react';
import MapView from '../MapView';
import { fetchNearbyAccessibilityMarkers, fetchAccessibleRoute } from '../../services/accessibilityService';
import './Map.css';

const destinationOptions = [
  {
    id: 'library',
    label: 'Downtown Library',
    description: 'Accessible entrance with elevator access',
    coordinates: [40.7121, -74.0015],
  },
  {
    id: 'transit',
    label: 'Central Transit Hub',
    description: 'Step-free route to the main platform',
    coordinates: [40.7138, -74.0082],
  },
  {
    id: 'community-center',
    label: 'Community Center',
    description: 'Ramp entry and accessible restroom access',
    coordinates: [40.7112, -74.0094],
  },
];

const routePreferenceOptions = [
  { id: 'avoidStairs', label: 'Avoid stairs' },
  { id: 'preferRamps', label: 'Prefer ramps' },
  { id: 'preferTransit', label: 'Prefer transit' },
  { id: 'stepFreeOnly', label: 'Step-free only' },
];

export default function Map() {
  const [activeFilters, setActiveFilters] = useState({
    wheelchair: false,
    elevators: false,
    restrooms: false,
    benches: false,
    parking: false,
    ramps: false,
  });

  const [userLocation, setUserLocation] = useState(null);
  const [mapCenter, setMapCenter] = useState([40.7128, -74.006]); // Default NYC
  const [markers, setMarkers] = useState([]);
  const [isLoading, setIsLoading] = useState(false);
  const [selectedDestinationId, setSelectedDestinationId] = useState(destinationOptions[0].id);
  const [routePreferences, setRoutePreferences] = useState({
    avoidStairs: true,
    preferRamps: true,
    preferTransit: false,
    stepFreeOnly: true,
  });
  const [routeResult, setRouteResult] = useState(null);
  const [routeLoading, setRouteLoading] = useState(false);
  const [routeMessage, setRouteMessage] = useState('Choose a destination to generate an accessible route.');

  const selectedDestination = destinationOptions.find((destination) => destination.id === selectedDestinationId) || destinationOptions[0];
  const startPoint = userLocation || mapCenter;

  // Request user location on mount
  useEffect(() => {
    if ('geolocation' in navigator) {
      navigator.geolocation.getCurrentPosition(
        (position) => {
          const location = [position.coords.latitude, position.coords.longitude];
          setUserLocation(location);
          setMapCenter(location);
          loadMarkers(location, activeFilters);
        },
        (error) => {
          console.error('Error getting location:', error);
          // Use default location if permission denied
          loadMarkers(mapCenter, activeFilters);
        }
      );
    } else {
      loadMarkers(mapCenter, activeFilters);
    }
  }, []);

  // Reload markers when filters change
  useEffect(() => {
    if (userLocation || mapCenter) {
      loadMarkers(userLocation || mapCenter, activeFilters);
    }
  }, [activeFilters]);

  const loadMarkers = async (location, filters) => {
    setIsLoading(true);
    try {
      const data = await fetchNearbyAccessibilityMarkers(location, filters);
      setMarkers(data);
    } catch (error) {
      console.error('Error loading markers:', error);
    } finally {
      setIsLoading(false);
    }
  };

  const toggleFilter = (filterName) => {
    setActiveFilters(prev => ({
      ...prev,
      [filterName]: !prev[filterName]
    }));
  };

  const handleLocationFound = (latlng) => {
    const location = [latlng.lat, latlng.lng];
    setUserLocation(location);
    setMapCenter(location);
    loadMarkers(location, activeFilters);
  };

  const toggleRoutePreference = (preferenceId) => {
    setRoutePreferences((previous) => ({
      ...previous,
      [preferenceId]: !previous[preferenceId],
    }));
  };

  const planRoute = async () => {
    if (!startPoint) {
      setRouteMessage('Location access is needed before we can calculate a route.');
      return;
    }

    setRouteLoading(true);
    setRouteMessage('Calculating accessible route...');

    try {
      const route = await fetchAccessibleRoute(startPoint, selectedDestination.coordinates, routePreferences);
      setRouteResult({
        ...route,
        destination: selectedDestination,
        preferences: routePreferences,
      });
      setRouteMessage(`Accessible route ready for ${selectedDestination.label}.`);
    } catch (error) {
      console.error('Error planning route:', error);
      setRouteResult(null);
      setRouteMessage('Unable to calculate the route right now. Try again in a moment.');
    } finally {
      setRouteLoading(false);
    }
  };

  const handleUseMyLocation = () => {
    if ('geolocation' in navigator) {
      navigator.geolocation.getCurrentPosition(
        (position) => {
          const location = [position.coords.latitude, position.coords.longitude];
          setUserLocation(location);
          setMapCenter(location);
          loadMarkers(location, activeFilters);
          setRouteMessage('Current location updated for route planning.');
        },
        () => {
          setRouteMessage('Location access is not available. Use the map center or try again.');
        }
      );
    }
  };

  const activePreferenceLabels = routePreferenceOptions
    .filter((option) => routePreferences[option.id])
    .map((option) => option.label);

  const filters = [
    { id: 'wheelchair', icon: '♿', label: 'Wheelchair Routes' },
    { id: 'elevators', icon: '🛗', label: 'Elevators' },
    { id: 'restrooms', icon: '🚻', label: 'Restrooms' },
    { id: 'benches', icon: '🪑', label: 'Benches' },
    { id: 'parking', icon: '🅿️', label: 'Accessible Parking' },
    { id: 'ramps', icon: '📐', label: 'Ramps' }
  ];

  return (
    <div className="map-page">
      <div className="map-header">
        <h1>Accessible Routes</h1>
        <p>Plan a route, inspect nearby accessibility signals, and compare the safest path options.</p>
      </div>

      <div className="map-workbench">
        <aside className="route-panel" aria-label="Accessible route planner">
          <section className="planner-section">
            <p className="section-kicker">Start point</p>
            <div className="location-card">
              <strong>{userLocation ? 'Your current location' : 'Map center'}</strong>
              <p>{startPoint[0].toFixed(4)}, {startPoint[1].toFixed(4)}</p>
              <button className="text-button" onClick={handleUseMyLocation} type="button">
                Use my location
              </button>
            </div>
          </section>

          <section className="planner-section">
            <p className="section-kicker">Destination</p>
            <div className="destination-list" role="list" aria-label="Quick destination presets">
              {destinationOptions.map((destination) => {
                const isSelected = destination.id === selectedDestinationId;
                return (
                  <button
                    key={destination.id}
                    type="button"
                    className={`destination-card ${isSelected ? 'selected' : ''}`}
                    onClick={() => setSelectedDestinationId(destination.id)}
                    aria-pressed={isSelected}
                  >
                    <strong>{destination.label}</strong>
                    <span>{destination.description}</span>
                  </button>
                );
              })}
            </div>
          </section>

          <section className="planner-section">
            <p className="section-kicker">Accessibility preferences</p>
            <div className="preference-grid" role="group" aria-label="Route preferences">
              {routePreferenceOptions.map((option) => (
                <button
                  key={option.id}
                  type="button"
                  className={`preference-chip ${routePreferences[option.id] ? 'active' : ''}`}
                  onClick={() => toggleRoutePreference(option.id)}
                  aria-pressed={routePreferences[option.id]}
                >
                  {option.label}
                </button>
              ))}
            </div>
            <p className="preference-summary">
              {activePreferenceLabels.length > 0
                ? `Active filters: ${activePreferenceLabels.join(', ')}`
                : 'No route preferences selected.'}
            </p>
          </section>

          <section className="planner-section planner-actions">
            <button
              className="route-button primary"
              aria-label={`Find accessible route to ${selectedDestination.label}`}
              onClick={planRoute}
              type="button"
              disabled={routeLoading}
            >
              <svg className="button-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 20l-5.447-2.724A1 1 0 013 16.382V5.618a1 1 0 011.447-.894L9 7m0 13l6-3m-6 3V7m6 10l4.553 2.276A1 1 0 0021 18.382V7.618a1 1 0 00-.553-.894L15 4m0 13V4m0 0L9 7" />
              </svg>
              <span>{routeLoading ? 'Planning route...' : 'Find accessible route'}</span>
            </button>

            <p className="route-message" aria-live="polite">
              {routeMessage}
            </p>
          </section>

          {routeResult && (
            <section className="planner-section route-result" aria-label="Route summary">
              <p className="section-kicker">Route summary</p>
              <strong>{routeResult.destination.label}</strong>
              <div className="route-metrics">
                <div>
                  <span>Distance</span>
                  <strong>{routeResult.distance} km</strong>
                </div>
                <div>
                  <span>Duration</span>
                  <strong>{routeResult.duration} min</strong>
                </div>
                <div>
                  <span>Accessibility</span>
                  <strong>{routeResult.accessibilityScore}/5</strong>
                </div>
              </div>

              {routeResult.warnings.length > 0 ? (
                <div className="route-warnings">
                  <span>Notes</span>
                  <ul>
                    {routeResult.warnings.map((warning) => (
                      <li key={warning}>{warning}</li>
                    ))}
                  </ul>
                </div>
              ) : (
                <p className="route-note">No accessibility warnings for this route preview.</p>
              )}
            </section>
          )}
        </aside>

        <div className="map-stack">
          <div className="filter-bar" role="toolbar" aria-label="Accessibility filters">
            <div className="filter-scroll">
              {filters.map(filter => (
                <button
                  key={filter.id}
                  className={`filter-btn ${activeFilters[filter.id] ? 'active' : ''}`}
                  onClick={() => toggleFilter(filter.id)}
                  aria-pressed={activeFilters[filter.id]}
                  aria-label={`${filter.label} filter ${activeFilters[filter.id] ? 'active' : 'inactive'}`}
                  type="button"
                >
                  <span className="filter-icon" aria-hidden="true">{filter.icon}</span>
                  <span className="filter-label">{filter.label}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="map-container" role="region" aria-label="Interactive map">
            <MapView
              center={mapCenter}
              zoom={15}
              markers={markers}
              filters={activeFilters}
              userLocation={userLocation}
              onLocationFound={handleLocationFound}
            />
            {isLoading && (
              <div className="map-loading" aria-live="polite">
                <div className="spinner" aria-hidden="true"></div>
                <span>Loading accessibility data...</span>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
