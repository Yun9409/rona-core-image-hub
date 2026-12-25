import assert from 'node:assert/strict';
import { describe, it } from 'node:test';
import {
  HTML_RESPONSE_ERROR_MESSAGE,
  INVALID_JSON_RESPONSE_ERROR_MESSAGE,
  parseSafeJsonResponse,
} from '../dist/index.js';

describe('parseSafeJsonResponse non-JSON and HTML defense', () => {
  it('throws clear Korean message when response has text/html content-type', async () => {
    const res = new Response('<!doctype html><html><body>502 Bad Gateway</body></html>', {
      status: 200,
      headers: { 'Content-Type': 'text/html; charset=utf-8' },
    });
    await assert.rejects(() => parseSafeJsonResponse(res), (err) => {
      assert.equal(err.message, HTML_RESPONSE_ERROR_MESSAGE);
      return true;
    });
  });

  it('throws clear Korean message when body starts with < despite json content-type', async () => {
    const res = new Response('  <!DOCTYPE html><html></html>', {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
    await assert.rejects(() => parseSafeJsonResponse(res), (err) => {
      assert.equal(err.message, HTML_RESPONSE_ERROR_MESSAGE);
      return true;
    });
  });

  it('throws clear Korean message on malformed non-HTML JSON body', async () => {
    const res = new Response('not-json-body', {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
    await assert.rejects(() => parseSafeJsonResponse(res), (err) => {
      assert.equal(err.message, INVALID_JSON_RESPONSE_ERROR_MESSAGE);
      return true;
    });
  });

  it('parses valid JSON responses normally', async () => {
    const res = new Response(JSON.stringify({ ok: true, items: [1, 2] }), {
      status: 200,
      headers: { 'Content-Type': 'application/json' },
    });
    assert.deepEqual(await parseSafeJsonResponse(res), { ok: true, items: [1, 2] });
  });
});
