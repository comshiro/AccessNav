/**
 * Accessibility Service
 * Handles fetching accessibility data from various sources
 * TODO: Replace mock data with actual API calls (Overpass API, backend, etc.)
 */

const API_BASE_URL = import.meta.env?.VITE_ML_API_URL || 'http://127.0.0.1:8001/api/v1';
const OVERPASS_URL = import.meta.env?.VITE_OVERPASS_URL || 'https://overpass-api.de/api/interpreter';
const NOMINATIM_URL = import.meta.env?.VITE_NOMINATIM_URL || 'https://nominatim.openstreetmap.org/search';

const WALKABLE_HIGHWAYS = new Set([
  'footway',
  'path',
  'pedestrian',
  'living_street',
  'residential',
  'service',
  'unclassified',
  'tertiary',
  'secondary',
  'primary',
  'track',
  'cycleway',
  'steps',
]);

function haversineMeters(start, end) {
  const toRadians = (value) => (value * Math.PI) / 180;
  const [lat1, lon1] = start;
  const [lat2, lon2] = end;
  const dLat = toRadians(lat2 - lat1);
  const dLon = toRadians(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRadians(lat1)) * Math.cos(toRadians(lat2)) * Math.sin(dLon / 2) ** 2;
  return 6371000 * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
}

function buildSyntheticRoutingGraph(start, end, segmentImages = {}) {
  const [startLat, startLng] = start;
  const [endLat, endLng] = end;
  const midLat = (startLat + endLat) / 2;
  const midLng = (startLng + endLng) / 2;

  const nodes = [
    { id: 'start', lat: startLat, lng: startLng },
    { id: 'north', lat: midLat + 0.0025, lng: midLng - 0.0018 },
    { id: 'center', lat: midLat, lng: midLng },
    { id: 'south', lat: midLat - 0.0025, lng: midLng + 0.0018 },
    { id: 'end', lat: endLat, lng: endLng },
  ];

  const coords = Object.fromEntries(nodes.map((node) => [node.id, [node.lat, node.lng]]));
  const edge = (u, v, segmentId, weightMultiplier = 1) => ({
    u,
    v,
    weight: Math.round(haversineMeters(coords[u], coords[v]) * weightMultiplier),
    segment_id: segmentId,
    image_sources: segmentImages[segmentId] || [],
  });

  return {
    nodes,
    edges: [
      edge('start', 'center', 'center_1', 1.0),
      edge('center', 'end', 'center_2', 1.0),
      edge('start', 'north', 'north_1', 1.1),
      edge('north', 'end', 'north_2', 1.1),
      edge('start', 'south', 'south_1', 1.12),
      edge('south', 'end', 'south_2', 1.12),
    ],
  };
}

function corridorBounds(start, end) {
  const [startLat, startLng] = start;
  const [endLat, endLng] = end;
  const latPadding = Math.min(0.01, Math.max(0.003, Math.abs(startLat - endLat) * 0.6 + 0.002));
  const lngPadding = Math.min(0.01, Math.max(0.003, Math.abs(startLng - endLng) * 0.6 + 0.002));

  return {
    south: Math.min(startLat, endLat) - latPadding,
    west: Math.min(startLng, endLng) - lngPadding,
    north: Math.max(startLat, endLat) + latPadding,
    east: Math.max(startLng, endLng) + lngPadding,
  };
}

function nearestNodeId(nodes, point) {
  let bestId = null;
  let bestDistance = Number.POSITIVE_INFINITY;

  for (const node of nodes) {
    const distance = haversineMeters(point, [node.lat, node.lng]);
    if (distance < bestDistance) {
      bestDistance = distance;
      bestId = node.id;
    }
  }

  return bestId;
}

function edgePenalty(tags, preferences = {}) {
  let multiplier = 1;
  if (tags.highway === 'steps') {
    if (preferences.stepFreeOnly || preferences.avoidStairs) {
      return { accessible: false, multiplier: Number.POSITIVE_INFINITY };
    }
    multiplier *= 4;
  }
  if (preferences.preferRamps && tags.ramp === 'yes') {
    multiplier *= 0.9;
  }
  if (tags.footway === 'crossing') {
    multiplier *= 1.05;
  }
  return { accessible: true, multiplier };
}

function buildOverpassQuery(start, end) {
  const { south, west, north, east } = corridorBounds(start, end);
  return `
    [out:json][timeout:25];
    (
      way["highway"](${south},${west},${north},${east});
    );
    (._;>;);
    out body;
  `;
}

function overpassToGraph(payload, start, end, preferences = {}, segmentImages = {}) {
  const nodesById = new Map();
  const ways = [];

  for (const element of payload.elements || []) {
    if (element.type === 'node') {
      nodesById.set(element.id, {
        id: `osm_node_${element.id}`,
        lat: element.lat,
        lng: element.lon,
      });
    } else if (element.type === 'way' && WALKABLE_HIGHWAYS.has(element.tags?.highway)) {
      ways.push(element);
    }
  }

  const graphNodes = [];
  const seenNodeIds = new Set();
  const edges = [];

  for (const way of ways) {
    const nodeRefs = (way.nodes || []).map((nodeId) => nodesById.get(nodeId)).filter(Boolean);
    if (nodeRefs.length < 2) {
      continue;
    }

    for (const node of nodeRefs) {
      if (!seenNodeIds.has(node.id)) {
        seenNodeIds.add(node.id);
        graphNodes.push(node);
      }
    }

    for (let index = 0; index < nodeRefs.length - 1; index += 1) {
      const current = nodeRefs[index];
      const next = nodeRefs[index + 1];
      const distance = haversineMeters([current.lat, current.lng], [next.lat, next.lng]);
      const segmentId = `way_${way.id}_${index}`;
      const penalty = edgePenalty(way.tags || {}, preferences);

      edges.push({
        u: current.id,
        v: next.id,
        weight: Math.round(distance * penalty.multiplier),
        segment_id: segmentId,
        image_sources: segmentImages[segmentId] || [],
        accessible: penalty.accessible,
        tags: way.tags || {},
      });
    }
  }

  if (graphNodes.length === 0 || edges.length === 0) {
    throw new Error('OSM returned no usable walking edges for this area');
  }

  const startNodeId = nearestNodeId(graphNodes, start);
  const endNodeId = nearestNodeId(graphNodes, end);
  if (!startNodeId || !endNodeId) {
    throw new Error('Could not snap start or destination to the walking graph');
  }

  const startNode = { id: 'start', lat: start[0], lng: start[1] };
  const endNode = { id: 'end', lat: end[0], lng: end[1] };
  const startNearest = graphNodes.find((node) => node.id === startNodeId);
  const endNearest = graphNodes.find((node) => node.id === endNodeId);

  return {
    nodes: [startNode, ...graphNodes, endNode],
    edges: [
      ...edges,
      {
        u: 'start',
        v: startNodeId,
        weight: Math.round(haversineMeters(start, [startNearest.lat, startNearest.lng])),
        segment_id: 'connector_start',
        image_sources: segmentImages.connector_start || [],
      },
      {
        u: endNodeId,
        v: 'end',
        weight: Math.round(haversineMeters([endNearest.lat, endNearest.lng], end)),
        segment_id: 'connector_end',
        image_sources: segmentImages.connector_end || [],
      },
    ],
  };
}

async function buildRoutingGraph(start, end, preferences = {}) {
  const segmentImages = preferences.segmentImages || {};
  const localWarnings = [];

  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), 8000);

  try {
    const response = await fetch(OVERPASS_URL, {
      method: 'POST',
      headers: { 'Content-Type': 'text/plain;charset=UTF-8' },
      body: buildOverpassQuery(start, end),
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    if (!response.ok) {
      throw new Error(`Overpass request failed with status ${response.status}`);
    }

    const payload = await response.json();
    const graph = overpassToGraph(payload, start, end, preferences, segmentImages);
    return { graph, localWarnings };
  } catch (error) {
    clearTimeout(timeoutId);
    const reason = error.name === 'AbortError' ? 'OSM data request timed out' : error.message;
    localWarnings.push(`Using fallback route graph because OSM routing data was unavailable: ${reason}`);
    return {
      graph: buildSyntheticRoutingGraph(start, end, segmentImages),
      localWarnings,
    };
  }
}

async function fetchOSRMRoute(start, end) {
  const url = `https://router.project-osrm.org/route/v1/foot/${start[1]},${start[0]};${end[1]},${end[0]}?geometries=geojson&steps=false&overview=full`;
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`OSRM request failed with status ${response.status}`);
  }
  const data = await response.json();
  if (!data.routes || data.routes.length === 0) {
    throw new Error('OSRM returned no routes for this pair of coordinates');
  }
  const route = data.routes[0];
  // OSRM returns [lng, lat]; Leaflet expects [lat, lng]
  const coordinates = route.geometry.coordinates.map(([lng, lat]) => [lat, lng]);
  return {
    coordinates,
    distance: Number((route.distance / 1000).toFixed(2)),
    duration: Math.max(1, Math.round(route.duration / 60)),
    accessibilityScore: null,
    warnings: ['Route calculated via OpenStreetMap routing. Accessibility analysis is unavailable while the local ML service is offline.'],
    excludedSegments: [],
    analyzedSegments: [],
    waypoints: [],
  };
}

/**
 * Fetch nearby accessibility markers based on location
 * @param {Array} location - [latitude, longitude]
 * @param {Object} filters - Active filter states
 * @returns {Promise<Array>} Array of accessibility markers
 */
export async function fetchNearbyAccessibilityMarkers(location, filters = {}) {
  // Simulate API delay
  await new Promise(resolve => setTimeout(resolve, 500));

  const [lat, lng] = location;

  // Mock data - In production, this would query:
  // 1. Backend API for community-verified accessibility reviews
  // 2. Overpass API for OSM accessibility tags (wheelchair=yes, etc.)
  // 3. Cached local data for offline support
  const allMarkers = [
    {
      id: 'marker-1',
      position: [lat + 0.002, lng + 0.002],
      type: 'wheelchair',
      title: 'Accessible Entrance',
      description: 'Wheelchair accessible entrance with automatic doors',
      rating: 4.5,
      reviewCount: 12,
      lastChecked: '2 days ago',
      osmId: 'node/123456789',
    },
    {
      id: 'marker-2',
      position: [lat - 0.003, lng + 0.001],
      type: 'elevators',
      title: 'Public Elevator',
      description: 'Working elevator to subway platform',
      rating: 4.0,
      reviewCount: 8,
      lastChecked: '1 week ago',
      osmId: 'node/234567890',
    },
    {
      id: 'marker-3',
      position: [lat + 0.001, lng - 0.002],
      type: 'restrooms',
      title: 'Accessible Restroom',
      description: 'Clean accessible restroom with grab bars',
      rating: 5.0,
      reviewCount: 24,
      lastChecked: 'Today',
      osmId: 'node/345678901',
    },
    {
      id: 'marker-4',
      position: [lat - 0.001, lng - 0.003],
      type: 'benches',
      title: 'Rest Area',
      description: 'Shaded bench area with back support',
      rating: 4.2,
      reviewCount: 6,
      lastChecked: '3 days ago',
      osmId: 'node/456789012',
    },
    {
      id: 'marker-5',
      position: [lat + 0.003, lng - 0.001],
      type: 'parking',
      title: 'Accessible Parking',
      description: 'Designated accessible parking spaces available',
      rating: 4.8,
      reviewCount: 15,
      lastChecked: 'Yesterday',
      osmId: 'node/567890123',
    },
    {
      id: 'marker-6',
      position: [lat - 0.002, lng + 0.003],
      type: 'ramps',
      title: 'Curb Ramp',
      description: 'Well-maintained curb ramp with good slope',
      rating: 4.7,
      reviewCount: 10,
      lastChecked: '5 days ago',
      osmId: 'node/678901234',
    },
  ];

  // Filter markers based on active filters
  // If no filters are active, show all markers
  const hasActiveFilters = Object.values(filters).some(value => value === true);
  
  if (!hasActiveFilters) {
    return allMarkers;
  }

  return allMarkers.filter(marker => filters[marker.type] === true);
}

/**
 * Fetch accessible route between two points
 * @param {Array} start - [latitude, longitude]
 * @param {Array} end - [latitude, longitude]
 * @param {Object} preferences - User accessibility preferences
 * @returns {Promise<Object>} Route data with waypoints
 */
export async function fetchAccessibleRoute(start, end, preferences = {}) {
  try {
    const { graph, localWarnings } = preferences.graph
      ? { graph: preferences.graph, localWarnings: [] }
      : await buildRoutingGraph(start, end, preferences);

    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), 12000);

    const response = await fetch(`${API_BASE_URL}/route`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        graph,
        source: 'start',
        target: 'end',
        excluded_segments: preferences.excludedSegments || [],
        analyze_segments: true,
      }),
      signal: controller.signal,
    });
    clearTimeout(timeoutId);

    const payload = await response.json();
    if (!response.ok) {
      const detail = payload.detail;
      const message = typeof detail === 'string' ? detail : detail?.message || 'Route planning failed';
      throw new Error(message);
    }

    const distanceKm = Number(((payload.estimated_meters || payload.total_weight || 0) / 1000).toFixed(2));
    const durationMinutes = Math.max(1, Math.round(((payload.estimated_meters || payload.total_weight || 0) / 1000) / 4.5 * 60));
    const analyzedSegments = payload.analyzed_segments || [];
    const accessibleSegments = analyzedSegments.filter((segment) => segment.accessible).length;
    const accessibilityScore = analyzedSegments.length
      ? Number(((accessibleSegments / analyzedSegments.length) * 5).toFixed(1))
      : 5.0;

    return {
      coordinates: payload.coordinates || [start, end],
      distance: distanceKm,
      duration: durationMinutes,
      accessibilityScore,
      warnings: [...localWarnings, ...(payload.warnings || [])],
      excludedSegments: payload.excluded_segments || [],
      analyzedSegments,
      waypoints: payload.nodes || [],
    };
  } catch (mlError) {
    // ML backend unavailable — fall back to OSRM for basic routing
    console.warn('ML route service unavailable, falling back to OSRM:', mlError.name === 'AbortError' ? 'request timed out' : mlError.message);
    return await fetchOSRMRoute(start, end);
  }
}

export async function searchDestinations(query) {
  const trimmedQuery = query.trim();
  if (trimmedQuery.length < 3) {
    return [];
  }

  const url = new URL(NOMINATIM_URL);
  url.searchParams.set('q', trimmedQuery);
  url.searchParams.set('format', 'jsonv2');
  url.searchParams.set('limit', '5');
  url.searchParams.set('addressdetails', '1');

  const response = await fetch(url.toString(), {
    headers: {
      Accept: 'application/json',
    },
  });

  if (!response.ok) {
    throw new Error(`Destination search failed with status ${response.status}`);
  }

  const payload = await response.json();
  return payload.map((result) => ({
    id: `search-${result.place_id}`,
    label: result.display_name.split(',')[0]?.trim() || result.display_name,
    description: result.display_name,
    coordinates: [Number(result.lat), Number(result.lon)],
  }));
}

/**
 * Submit accessibility review for a location
 * @param {Object} review - Review data
 * @returns {Promise<Object>} Submitted review with ID
 */
export async function submitAccessibilityReview(review) {
  // TODO: POST to backend API
  await new Promise(resolve => setTimeout(resolve, 1000));

  return {
    id: `review-${Date.now()}`,
    ...review,
    timestamp: new Date().toISOString(),
  };
}

/**
 * Report accessibility issue
 * @param {Object} issue - Issue details
 * @returns {Promise<Object>} Submitted issue with ID
 */
export async function reportAccessibilityIssue(issue) {
  // TODO: POST to backend API
  await new Promise(resolve => setTimeout(resolve, 1000));

  return {
    id: `issue-${Date.now()}`,
    ...issue,
    status: 'pending',
    timestamp: new Date().toISOString(),
  };
}
