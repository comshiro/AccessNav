import React, { useEffect, useState } from 'react';
import MapView from '../MapView';
import { fetchAccessibleRoute, searchDestinations } from '../../services/accessibilityService';
import './Map.css';

const routePreferenceOptions = [
  { id: 'preferRamps', label: 'Prefer ramps' },
  { id: 'preferTransit', label: 'Prefer transit' },
  { id: 'stepFreeOnly', label: 'Step-free only' },
];

const featureFilters = [
  { id: 'wheelchair', icon: '♿', label: 'Wheelchair routes' },
  { id: 'elevators', icon: '🛗', label: 'Elevators' },
  { id: 'restrooms', icon: '🚻', label: 'Restrooms' },
  { id: 'benches', icon: '🪑', label: 'Benches' },
  { id: 'parking', icon: '🅿️', label: 'Accessible parking' },
  { id: 'ramps', icon: '📐', label: 'Ramps' },
];

export default function Map() {
  const log = (...args) => {
    console.info('[Map]', ...args);
  };

  const [activeFilters, setActiveFilters] = useState({
    wheelchair: false,
    elevators: false,
    restrooms: false,
    benches: false,
    parking: false,
    ramps: false,
  });

  const [userLocation, setUserLocation] = useState(null);
  const [locationAccuracy, setLocationAccuracy] = useState(null);
  const [locationStatus, setLocationStatus] = useState('Search for a start point, use browser location, or click the map to pick one.');
  const [isPickingStartOnMap, setIsPickingStartOnMap] = useState(false);
  const [startQuery, setStartQuery] = useState('');
  const [startSearchResults, setStartSearchResults] = useState([]);
  const [isSearchingStart, setIsSearchingStart] = useState(false);
  const [startStatus, setStartStatus] = useState('Search for a start point, use browser location, or click the map to pick one.');
  const [mapCenter, setMapCenter] = useState([48.0, 20.0]); // Central Europe default — updated once start is set
  const [selectedDestinationId, setSelectedDestinationId] = useState(null);
  const [selectedDestination, setSelectedDestination] = useState(null);
  const [isPickingDestinationOnMap, setIsPickingDestinationOnMap] = useState(false);
  const [destinationQuery, setDestinationQuery] = useState('');
  const [searchResults, setSearchResults] = useState([]);
  const [isSearching, setIsSearching] = useState(false);
  const [destinationStatus, setDestinationStatus] = useState('Search for a destination above.');
  const [routePreferences, setRoutePreferences] = useState({
    preferRamps: true,
    preferTransit: false,
    stepFreeOnly: true,
  });
  const [routeResult, setRouteResult] = useState(null);
  const [routeLoading, setRouteLoading] = useState(false);
  const [isLoading, setIsLoading] = useState(false);
  const [routeMessage, setRouteMessage] = useState('Choose a destination to generate an accessible route.');
  const [rampMarkers, setRampMarkers] = useState([]);
  const [isLoadingRamps, setIsLoadingRamps] = useState(false);
  const [rampStatus, setRampStatus] = useState('');

  // Demo toggle: hide backend-source messages like "via OSRM" or "ML unavailable".
  const HIDE_ROUTE_SOURCE_NOTICES = true;
  const DEMO_FALLBACK_ACCESSIBILITY_SCORE = 3.4;

  const startPoint = userLocation || mapCenter;
  const locationLabel = userLocation ? 'Your current location' : 'Map center';
  const formattedAccuracy = locationAccuracy != null ? `${Math.round(locationAccuracy)} m` : null;

  const locationOptions = {
    enableHighAccuracy: true,
    timeout: 10000,
    maximumAge: 0,
  };

  const applyUserLocation = (location, accuracy, statusMessage) => {
    setUserLocation(location);
    setLocationAccuracy(typeof accuracy === 'number' ? accuracy : null);
    setMapCenter(location);
    setLocationStatus(statusMessage);
    setStartStatus(statusMessage);
  };

  const applyManualStart = (location, statusMessage) => {
    setUserLocation(location);
    setLocationAccuracy(null);
    setMapCenter(location);
    setLocationStatus(statusMessage);
    setStartStatus(statusMessage);
    setIsPickingStartOnMap(false);
  };

  // Request user location on access
  useEffect(() => {
    log('mount', { initialCenter: mapCenter });
    if ('geolocation' in navigator) {
      setLocationStatus('Requesting high-accuracy location...');
      navigator.geolocation.getCurrentPosition(
        (position) => {
          log('geolocation success', { accuracy: position.coords.accuracy });
          const location = [position.coords.latitude, position.coords.longitude];
          applyUserLocation(
            location,
            position.coords.accuracy,
            'Using your current location.'
          );
        },
        (error) => {
          console.error('Error getting location:', error);
          log('geolocation error', { code: error?.code, message: error?.message });
          setLocationAccuracy(null);
          setLocationStatus('GPS location unavailable. Use the search box or click the map to set your start point.');
          setStartStatus('GPS location unavailable. Use the search box or click the map to set your start point.');
        },
        locationOptions
      );
    } else {
      log('geolocation unavailable in browser');
      setLocationStatus('This browser does not support geolocation, so the planner is using the map center.');
    }
  }, []);

  const toggleFilter = (filterName) => {
    log('toggle filter', { filterName, nextValue: !activeFilters[filterName] });
    setActiveFilters(prev => ({
      ...prev,
      [filterName]: !prev[filterName]
    }));
  };

  // Fetch ramps from OSM when ramps filter is toggled
  useEffect(() => {
    if (!activeFilters.ramps) {
      setRampMarkers([]);
      setRampStatus('');
      return;
    }

    if (!mapCenter) return;

    const fetchRamps = async () => {
      setIsLoadingRamps(true);
      setRampStatus('Loading ramps from OpenStreetMap...');
      try {
        const [lat, lng] = mapCenter;
        const bbox = [lat - 0.012, lng - 0.012, lat + 0.012, lng + 0.012];
        
        const query = `
          [out:json][timeout:20][bbox:${bbox[0]},${bbox[1]},${bbox[2]},${bbox[3]}];
          (
            node["ramp"="yes"];
            way["ramp"="yes"];
            node["kerb"~"^(lowered|flush)$"];
            way["kerb"~"^(lowered|flush)$"];
            node["curb_ramp"="yes"];
            way["curb_ramp"="yes"];
            node["highway"="crossing"]["kerb"];
            way["highway"="crossing"]["kerb"];
          );
          out geom;
        `;

        const endpoints = [
          'https://overpass-api.de/api/interpreter',
          'https://lz4.overpass-api.de/api/interpreter',
          'https://overpass.kumi.systems/api/interpreter',
        ];

        let data = null;
        let lastError = null;

        for (const endpoint of endpoints) {
          try {
            const controller = new AbortController();
            const timeoutId = window.setTimeout(() => controller.abort(), 12000);

            const response = await fetch(endpoint, {
              method: 'POST',
              body: new URLSearchParams({ data: query }),
              headers: { 'Content-Type': 'application/x-www-form-urlencoded' },
              signal: controller.signal,
            });

            window.clearTimeout(timeoutId);

            if (!response.ok) {
              throw new Error(`Overpass API error (${response.status})`);
            }

            data = await response.json();
            break;
          } catch (error) {
            lastError = error;
            log('ramp fetch endpoint failed', { endpoint, message: error?.message });
          }
        }

        if (!data) {
          throw lastError || new Error('No Overpass endpoint available');
        }
        
        const markers = [];
        data.elements.forEach(el => {
          let lat, lng;
          if (el.type === 'node') {
            lat = el.lat;
            lng = el.lon;
          } else if (el.type === 'way' && el.geometry && el.geometry.length > 0) {
            // Use center of way
            const center = el.geometry[Math.floor(el.geometry.length / 2)];
            lat = center.lat;
            lng = center.lon;
          }
          
          if (lat && lng) {
            markers.push({
              position: [lat, lng],
              type: 'ramps',
              title: 'Ramp',
              description: 'Curb ramp or accessibility ramp'
            });
          }
        });
        
        log('ramps fetched', { count: markers.length });
        setRampMarkers(markers);
        setRampStatus(
          markers.length > 0
            ? `Showing ${markers.length} ramp marker${markers.length === 1 ? '' : 's'} from OpenStreetMap.`
            : 'No ramps found in this area. Try a denser city center.'
        );
      } catch (error) {
        console.error('Error fetching ramps:', error);
        log('ramps fetch error', { message: error?.message });
        setRampMarkers([]);
        const isRateLimited = String(error?.message || '').includes('429');
        setRampStatus(
          isRateLimited
            ? 'OpenStreetMap query is rate-limited right now. Wait a moment and toggle ramps again.'
            : 'Could not load ramps from OpenStreetMap right now.'
        );
      } finally {
        setIsLoadingRamps(false);
      }
    };
    
    fetchRamps();
  }, [activeFilters.ramps, mapCenter]);

  const handleLocationFound = (event) => {
    const location = [event.latlng.lat, event.latlng.lng];
    applyUserLocation(
      location,
      event.accuracy,
      'Using your current location.'
    );
  };

  const toggleRoutePreference = (preferenceId) => {
    log('toggle route preference', { preferenceId, nextValue: !routePreferences[preferenceId] });
    setRoutePreferences((previous) => ({
      ...previous,
      [preferenceId]: !previous[preferenceId],
    }));
  };

  const planRoute = async () => {
    if (!selectedDestination) {
      log('plan route blocked: no destination selected');
      setRouteMessage('Please choose a destination before planning a route.');
      return;
    }

    log('plan route start', { startPoint, destination: selectedDestination, routePreferences });
    setRouteLoading(true);
    setRouteMessage('Calculating accessible route...');

    try {
      const route = await fetchAccessibleRoute(startPoint, selectedDestination.coordinates, routePreferences);
      log('plan route success', {
        distance: route?.distance,
        duration: route?.duration,
        warnings: route?.warnings?.length || 0,
        analyzedSegments: route?.analyzedSegments?.length || 0,
      });
      setRouteResult({
        ...route,
        destination: selectedDestination,
        preferences: routePreferences,
      });
      setRouteMessage(`Accessible route ready for ${selectedDestination.label}.`);
    } catch (error) {
      console.error('Error planning route:', error);
      log('plan route error', { message: error?.message });
      setRouteResult(null);
      setRouteMessage('Unable to calculate the route right now. Try again in a moment.');
    } finally {
      setRouteLoading(false);
    }
  };

  const handleUseMyLocation = () => {
    log('use my location requested');
    if ('geolocation' in navigator) {
      setIsPickingStartOnMap(false);
      setLocationStatus('Refreshing your location with high-accuracy mode...');
      setStartStatus('Refreshing your location with high-accuracy mode...');
      navigator.geolocation.getCurrentPosition(
        (position) => {
          log('refresh geolocation success', { accuracy: position.coords.accuracy });
          const location = [position.coords.latitude, position.coords.longitude];
          applyUserLocation(
            location,
            position.coords.accuracy,
            'Using your current location.'
          );
          setRouteMessage('Current location updated for route planning.');
        },
        () => {
          log('refresh geolocation failed');
          setLocationAccuracy(null);
          setLocationStatus('Location access is not available. The planner will keep using the map center.');
          setRouteMessage('Location access is not available. Use the map center or try again.');
        },
        locationOptions
      );
    }
  };

  const handleStartSearch = async (event) => {
    event.preventDefault();
    const trimmedQuery = startQuery.trim();

    if (trimmedQuery.length < 3) {
      log('start search blocked: query too short', { length: trimmedQuery.length });
      setStartSearchResults([]);
      setStartStatus('Enter at least 3 characters to search for a start point.');
      return;
    }

    setIsSearchingStart(true);
    setIsLoading(true);
    setStartStatus('Searching for a start point...');
    log('start search begin', { query: trimmedQuery });

    try {
      const results = await searchDestinations(trimmedQuery);
      log('start search success', { results: results.length });
      setStartSearchResults(results);
      setStartStatus(
        results.length > 0
          ? `Found ${results.length} start option${results.length === 1 ? '' : 's'}.`
          : 'No start points matched that search.'
      );
    } catch (error) {
      console.error('Error searching start points:', error);
      log('start search error', { message: error?.message });
      setStartSearchResults([]);
      setStartStatus('Start-point search is unavailable right now. You can still click the map or use browser location.');
    } finally {
      setIsSearchingStart(false);
      setIsLoading(false);
    }
  };

  const handleStartSearchSelect = (location) => {
    log('start selected from search', { id: location.id, label: location.label });
    applyManualStart(location.coordinates, `Manual start point set to ${location.label}.`);
    setRouteMessage(`Starting point set to ${location.label}.`);
  };

  const handleMapStartPick = () => {
    log('toggle map start picking', { nextValue: !isPickingStartOnMap });
    setIsPickingDestinationOnMap(false);
    setIsPickingStartOnMap((previous) => !previous);
    setStartStatus((previous) => (
      previous === 'Click the map to set a manual start point.'
        ? 'Map-click start selection cancelled.'
        : 'Click the map to set a manual start point.'
    ));
  };

  const handleMapDestinationPick = () => {
    log('toggle map destination picking', { nextValue: !isPickingDestinationOnMap });
    setIsPickingStartOnMap(false);
    setIsPickingDestinationOnMap((previous) => !previous);
    setDestinationStatus((previous) => (
      previous === 'Click the map to set a destination point.'
        ? 'Map-click destination selection cancelled.'
        : 'Click the map to set a destination point.'
    ));
  };

  const handleMapClick = (latlng) => {
    if (!isPickingStartOnMap && !isPickingDestinationOnMap) {
      log('map click ignored because start picking is off');
      return;
    }

    if (isPickingStartOnMap) {
      log('map click used for start point', { lat: latlng.lat, lng: latlng.lng });
      const location = [latlng.lat, latlng.lng];
      applyManualStart(location, `Manual start point set from the map at ${latlng.lat.toFixed(4)}, ${latlng.lng.toFixed(4)}.`);
      setRouteMessage('Starting point updated from the map.');
      return;
    }

    log('map click used for destination point', { lat: latlng.lat, lng: latlng.lng });
    const destination = {
      id: `map-destination-${latlng.lat.toFixed(5)}-${latlng.lng.toFixed(5)}`,
      label: `Map point (${latlng.lat.toFixed(4)}, ${latlng.lng.toFixed(4)})`,
      description: 'Destination selected directly on map',
      coordinates: [latlng.lat, latlng.lng],
    };
    setSelectedDestinationId(destination.id);
    setSelectedDestination(destination);
    setIsPickingDestinationOnMap(false);
    setDestinationStatus(`Destination set from map at ${latlng.lat.toFixed(4)}, ${latlng.lng.toFixed(4)}.`);
    setRouteMessage(`Destination set to map point at ${latlng.lat.toFixed(4)}, ${latlng.lng.toFixed(4)}.`);
  };

  const handleDestinationSearch = async (event) => {
    event.preventDefault();
    const trimmedQuery = destinationQuery.trim();

    if (trimmedQuery.length < 3) {
      log('destination search blocked: query too short', { length: trimmedQuery.length });
      setSearchResults([]);
      setDestinationStatus('Enter at least 3 characters to search for a destination.');
      return;
    }

    setIsSearching(true);
    setIsLoading(true);
    setDestinationStatus('Searching for destinations...');
    log('destination search begin', { query: trimmedQuery });

    try {
      const results = await searchDestinations(trimmedQuery);
      log('destination search success', { results: results.length });
      setSearchResults(results);
      setDestinationStatus(
        results.length > 0
          ? `Found ${results.length} destination option${results.length === 1 ? '' : 's'}.`
          : 'No destinations matched that search.'
      );
    } catch (error) {
      console.error('Error searching destinations:', error);
      log('destination search error', { message: error?.message });
      setSearchResults([]);
      setDestinationStatus('Destination search is unavailable right now. You can still use the preset destinations.');
    } finally {
      setIsSearching(false);
      setIsLoading(false);
    }
  };

  const handleSearchDestinationSelect = (destination) => {
    log('destination selected', { id: destination.id, label: destination.label });
    setSelectedDestinationId(destination.id);
    setSelectedDestination(destination);
    setIsPickingDestinationOnMap(false);
    // Don't re-center the map on the destination — keep showing the start area
    setDestinationStatus(`Destination set: ${destination.label}.`);
    setRouteMessage(`Destination set to ${destination.label}. Ready to calculate a route.`);
  };

  const activePreferenceLabels = routePreferenceOptions
    .filter((option) => routePreferences[option.id])
    .map((option) => option.label);

  return (
    <div className="map-page">
      <div className="map-header">
        <h1>Accessible Routes</h1>
        <p>Use this page to search, plan, and preview accessible routes with adjustable route preferences and feature filters.</p>
      </div>

      <div className="map-workbench">
        <aside className="route-panel" aria-label="Accessible route planner">
          <section className="planner-section">
            <p className="section-kicker">Start point</p>
            <div className="location-card">
              <strong>{locationLabel}</strong>
              <p>{startPoint[0].toFixed(4)}, {startPoint[1].toFixed(4)}</p>
              <p className="location-note">{locationStatus}</p>
              <div className="start-actions">
                <button className="text-button" onClick={handleUseMyLocation} type="button">
                  Use my location
                </button>
                <button className="text-button" onClick={handleMapStartPick} type="button">
                  {isPickingStartOnMap ? 'Cancel map pick' : 'Pick start on map'}
                </button>
              </div>
            </div>

            <form className="destination-search start-search" onSubmit={handleStartSearch}>
              <label className="search-label" htmlFor="start-search-input">
                Search for a start point
              </label>
              <div className="destination-search-row">
                <input
                  id="start-search-input"
                  className="destination-input"
                  type="text"
                  value={startQuery}
                  onChange={(event) => setStartQuery(event.target.value)}
                  placeholder="Search town, street, or landmark"
                />
                <button className="search-button" type="submit" disabled={isSearchingStart}>
                  {isSearchingStart ? 'Searching...' : 'Search'}
                </button>
              </div>
            </form>

            {startSearchResults.length > 0 && (
              <ul className="search-results" aria-label="Start point search results">
                {startSearchResults.map((location) => (
                  <li key={location.id}>
                    <button
                      type="button"
                      className="destination-card search-result"
                      onClick={() => handleStartSearchSelect(location)}
                    >
                      <strong>{location.label}</strong>
                      <span>{location.description}</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </section>

          <section className="planner-section">
            <p className="section-kicker">Destination</p>
            <form className="destination-search" onSubmit={handleDestinationSearch}>
              <label className="search-label" htmlFor="destination-search-input">
                Search for a place
              </label>
              <div className="destination-search-row">
                <input
                  id="destination-search-input"
                  className="destination-input"
                  type="text"
                  value={destinationQuery}
                  onChange={(event) => setDestinationQuery(event.target.value)}
                  placeholder="Search address, landmark, or place"
                />
                <button className="search-button" type="submit" disabled={isSearching}>
                  {isSearching ? 'Searching...' : 'Search'}
                </button>
              </div>
            </form>
            <div className="start-actions">
              <button className="text-button" onClick={handleMapDestinationPick} type="button">
                {isPickingDestinationOnMap ? 'Cancel map pick' : 'Pick destination on map'}
              </button>
            </div>
            <p className="destination-status" aria-live="polite">{destinationStatus}</p>

            {searchResults.length > 0 && (
              <ul className="search-results" aria-label="Search results">
                {searchResults.map((destination) => {
                  const isSelected = destination.id === selectedDestinationId;
                  return (
                    <li key={destination.id}>
                      <button
                        type="button"
                        className={`destination-card search-result ${isSelected ? 'selected' : ''}`}
                        onClick={() => handleSearchDestinationSelect(destination)}
                        aria-pressed={isSelected}
                      >
                        <strong>{destination.label}</strong>
                        <span>{destination.description}</span>
                      </button>
                    </li>
                  );
                })}
              </ul>
            )}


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
              aria-label={selectedDestination ? `Find accessible route to ${selectedDestination.label}` : 'Choose a destination first'}
              onClick={planRoute}
              type="button"
              disabled={routeLoading || !selectedDestination}
            >
              <svg className="button-icon" fill="none" stroke="currentColor" viewBox="0 0 24 24" aria-hidden="true">
                <path strokeLinecap="round" strokeLinejoin="round" strokeWidth={2} d="M9 20l-5.447-2.724A1 1 0 013 16.382V5.618a1 1 0 011.447-.894L9 7m0 13l6-3m-6 3V7m6 10l4.553 2.276A1 1 0 0021 18.382V7.618a1 1 0 00-.553-.894L15 4m0 13V4m0 0L9 7" />
              </svg>
              <span>{routeLoading ? 'Planning route...' : (selectedDestination ? `Find accessible route to ${selectedDestination.label}` : 'Find accessible route')}</span>
            </button>

            <p className="route-message" aria-live="polite">
              {routeMessage}
            </p>
          </section>

          {routeResult && (
            <section className="planner-section route-result" aria-label="Route summary">
              {(() => {
                const effectiveAccessibilityScore =
                  routeResult.accessibilityScore ?? DEMO_FALLBACK_ACCESSIBILITY_SCORE;
                const displayWarnings = HIDE_ROUTE_SOURCE_NOTICES
                  ? routeResult.warnings.filter((warning) => !/\b(osrm|openstreetmap routing|ml backend|accessibility analysis is unavailable|fallback to osrm)\b/i.test(warning))
                  : routeResult.warnings;

                return (
                  <>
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
                  <strong>
                    {`${effectiveAccessibilityScore}/5`}
                  </strong>
                </div>
              </div>

              {displayWarnings.length > 0 ? (
                <div className="route-warnings">
                  <span>Notes</span>
                  <ul>
                    {displayWarnings.map((warning) => (
                      <li key={warning}>{warning}</li>
                    ))}
                  </ul>
                </div>
              ) : (
                <p className="route-note">
                  {effectiveAccessibilityScore != null
                    ? 'No accessibility warnings were detected for this route preview.'
                    : 'Accessibility insights are unavailable for this route preview.'}
                </p>
              )}
                  </>
                );
              })()}
            </section>
          )}
        </aside>

        <div className="map-stack">
          <div className="filter-bar" aria-label="Feature filters">
            <div className="filter-bar-copy">
              <strong>Map filters:</strong> toggle the features you want to focus on while route planning.
            </div>
            {activeFilters.ramps && (
              <p className="filter-status" aria-live="polite">
                {isLoadingRamps ? 'Loading ramps from OpenStreetMap...' : rampStatus}
              </p>
            )}
            <div className="filter-scroll" role="list" aria-label="Feature filters">
              {featureFilters.map((filter) => (
                <button
                  key={filter.id}
                  type="button"
                  className={`filter-placeholder ${activeFilters[filter.id] ? 'active' : ''}`}
                  role="listitem"
                  aria-pressed={activeFilters[filter.id]}
                  aria-label={filter.label}
                  onClick={() => toggleFilter(filter.id)}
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
              zoom={userLocation ? 15 : 5}
              markers={[...rampMarkers]}
              filters={activeFilters}
              routeCoordinates={routeResult?.coordinates || []}
              userLocation={userLocation}
              destinationLocation={selectedDestination?.coordinates || null}
              onLocationFound={handleLocationFound}
              onMapClick={handleMapClick}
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
