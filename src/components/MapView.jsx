import React, { useEffect, useRef, useState } from 'react';
import { MapContainer, Marker, Popup, Polyline, TileLayer, useMap, useMapEvents } from 'react-leaflet';
import L from 'leaflet';
import 'leaflet/dist/leaflet.css';
import './MapView.css';

// Fix for default marker icons in Leaflet with Vite
delete L.Icon.Default.prototype._getIconUrl;
L.Icon.Default.mergeOptions({
  iconRetinaUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon-2x.png',
  iconUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-icon.png',
  shadowUrl: 'https://unpkg.com/leaflet@1.9.4/dist/images/marker-shadow.png',
});

// Custom accessible location icons
const createAccessibleIcon = (type, color) => {
  return L.divIcon({
    className: 'custom-icon',
    html: `
      <div class="marker-pin" style="background-color: ${color};">
        <i class="marker-icon" aria-label="${type}"></i>
      </div>
    `,
    iconSize: [30, 42],
    iconAnchor: [15, 42],
    popupAnchor: [0, -42],
  });
};

// Component to handle map events and user location
function MapController({ center, onLocationFound, onMapClick, routeCoordinates, userLocation }) {
  const map = useMap();

  // Single effect with priority: route bounds > user location > generic center
  useEffect(() => {
    if (routeCoordinates && routeCoordinates.length > 1) {
      map.fitBounds(routeCoordinates, { padding: [40, 40] });
    } else if (userLocation) {
      map.setView(userLocation, 16);
    } else if (center) {
      map.setView(center, map.getZoom());
    }

    // Leaflet can render black/blank areas when container size changes.
    window.requestAnimationFrame(() => {
      map.invalidateSize({ pan: false, debounceMoveend: true });
    });
  }, [center, map, routeCoordinates, userLocation]);

  useEffect(() => {
    const container = map.getContainer();
    if (!container) {
      return undefined;
    }

    const invalidate = () => {
      map.invalidateSize({ pan: false, debounceMoveend: true });
    };

    // Give CSS layout a moment to settle on mount.
    const timer = window.setTimeout(invalidate, 120);

    let resizeObserver;
    if (typeof ResizeObserver !== 'undefined') {
      resizeObserver = new ResizeObserver(() => invalidate());
      resizeObserver.observe(container);
    }

    window.addEventListener('resize', invalidate);

    return () => {
      window.clearTimeout(timer);
      window.removeEventListener('resize', invalidate);
      if (resizeObserver) {
        resizeObserver.disconnect();
      }
    };
  }, [map]);

  useMapEvents({
    locationfound(e) {
      if (onLocationFound) {
        onLocationFound(e);
      }
    },
    click(e) {
      if (onMapClick) {
        onMapClick(e.latlng);
      }
    },
  });

  return null;
}

/**
 * MapView - Accessible map component using OpenStreetMap + Leaflet
 * 
 * @param {Object} props
 * @param {Array} props.center - [latitude, longitude] for map center
 * @param {number} props.zoom - Zoom level (default: 13)
 * @param {Array} props.markers - Array of marker objects { position: [lat, lng], type: 'wheelchair'|'elevator'|'restroom'|'bench'|'parking'|'ramp', title: string, description: string }
 * @param {Object} props.filters - Active filter states { wheelchair: bool, elevators: bool, restrooms: bool, benches: bool, parking: bool, ramps: bool }
 * @param {Function} props.onLocationFound - Callback when user location is found
 * @param {Array} props.userLocation - User's current location [lat, lng]
 */
export default function MapView({
  center = [48.0, 20.0], // Central Europe default
  zoom = 5,
  markers = [],
  filters = {},
  onLocationFound,
  onMapClick,
  routeCoordinates = [],
  userLocation,
  destinationLocation = null,
}) {
  const mapRef = useRef(null);
  const [isLocating, setIsLocating] = useState(false);

  // Filter markers based on active filters
  const filteredMarkers = markers.filter(marker => {
    if (!marker.type) return true;
    return filters[marker.type] !== false;
  });

  // Icon colors for different accessibility features
  const iconColors = {
    wheelchair: '#4285F4',
    elevators: '#34A853',
    restrooms: '#FBBC04',
    benches: '#EA4335',
    parking: '#9C27B0',
    ramps: '#00BCD4',
  };

  const handleLocateUser = () => {
    setIsLocating(true);
    if (mapRef.current) {
      mapRef.current.locate({
        setView: true,
        maxZoom: 16,
        enableHighAccuracy: true,
        timeout: 10000,
        maximumAge: 0,
      });
    }
    setTimeout(() => setIsLocating(false), 2000);
  };

  return (
    <div className="map-view-container" role="application" aria-label="Accessible navigation map">
      <MapContainer
        center={center}
        zoom={zoom}
        style={{ height: '100%', width: '100%' }}
        ref={mapRef}
        zoomControl={true}
        attributionControl={true}
      >
        {/* OpenStreetMap tile layer */}
        <TileLayer
          attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors'
          url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
          maxZoom={19}
        />

        {/* Map controller for events */}
        <MapController
          center={center}
          onLocationFound={onLocationFound}
          onMapClick={onMapClick}
          routeCoordinates={routeCoordinates}
          userLocation={userLocation}
        />

        {routeCoordinates.length > 1 && (
          <Polyline
            positions={routeCoordinates}
            pathOptions={{ color: '#0F9D58', weight: 6, opacity: 0.85 }}
          />
        )}

        {/* Destination marker */}
        {destinationLocation && (
          <Marker
            position={destinationLocation}
            icon={L.divIcon({
              className: 'destination-marker',
              html: `
                <div class="destination-pin" role="img" aria-label="Route destination">
                  <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="#EA4335" width="28" height="28">
                    <path d="M12 2C8.13 2 5 5.13 5 9c0 5.25 7 13 7 13s7-7.75 7-13c0-3.87-3.13-7-7-7zm0 9.5c-1.38 0-2.5-1.12-2.5-2.5s1.12-2.5 2.5-2.5 2.5 1.12 2.5 2.5-1.12 2.5-2.5 2.5z"/>
                  </svg>
                </div>
              `,
              iconSize: [28, 36],
              iconAnchor: [14, 36],
              popupAnchor: [0, -36],
            })}
          >
            <Popup>
              <strong>Destination</strong>
            </Popup>
          </Marker>
        )}

        {/* User location marker */}
        {userLocation && (
          <Marker
            position={userLocation}
            icon={L.divIcon({
              className: 'user-location-marker',
              html: `
                <div class="user-location-dot" role="img" aria-label="Your current location">
                  <div class="pulse-ring"></div>
                </div>
              `,
              iconSize: [20, 20],
              iconAnchor: [10, 10],
            })}
          >
            <Popup>
              <strong>Your Location</strong>
            </Popup>
          </Marker>
        )}

        {/* Accessibility markers */}
        {filteredMarkers.map((marker, index) => (
          <Marker
            key={`marker-${index}`}
            position={marker.position}
            icon={createAccessibleIcon(marker.type, iconColors[marker.type] || '#4285F4')}
            eventHandlers={{
              click: () => {
                // Announce to screen readers
                const announcement = `Selected ${marker.type}: ${marker.title}`;
                const liveRegion = document.getElementById('map-announcer');
                if (liveRegion) {
                  liveRegion.textContent = announcement;
                }
              },
            }}
          >
            <Popup>
              <div className="marker-popup">
                <h3>{marker.title}</h3>
                {marker.description && <p>{marker.description}</p>}
                {marker.rating && (
                  <div className="rating" aria-label={`Rating: ${marker.rating} out of 5 stars`}>
                    {'★'.repeat(Math.floor(marker.rating))}
                    {'☆'.repeat(5 - Math.floor(marker.rating))}
                    <span className="rating-text">({marker.rating}/5)</span>
                  </div>
                )}
                {marker.lastChecked && (
                  <p className="last-checked">
                    <small>Last checked: {marker.lastChecked}</small>
                  </p>
                )}
              </div>
            </Popup>
          </Marker>
        ))}
      </MapContainer>

      {/* Locate me button */}
      <button
        className={`locate-button ${isLocating ? 'locating' : ''}`}
        onClick={handleLocateUser}
        aria-label="Center map on my location"
        title="Find my location"
      >
        <svg
          xmlns="http://www.w3.org/2000/svg"
          width="24"
          height="24"
          viewBox="0 0 24 24"
          fill="none"
          stroke="currentColor"
          strokeWidth="2"
          strokeLinecap="round"
          strokeLinejoin="round"
          aria-hidden="true"
        >
          <circle cx="12" cy="12" r="10" />
          <circle cx="12" cy="12" r="3" />
        </svg>
      </button>

      {/* Screen reader announcements */}
      <div
        id="map-announcer"
        className="sr-only"
        role="status"
        aria-live="polite"
        aria-atomic="true"
      />
    </div>
  );
}
