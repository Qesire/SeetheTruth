import { catalog } from '../lib/catalog.js';

export function GET() {
  return Response.json(catalog);
}
