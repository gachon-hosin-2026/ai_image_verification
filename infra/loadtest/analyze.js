// k6 부하 테스트 — POST /api/v1/analyze/image
// 1. IMG_DIR/list.txt 에 적힌 이미지를 VU(가상 사용자)마다 돌아가며 올림
// 2. VU 는 응답을 받자마자 다음 사진을 올림 (생각하는 시간 없음 = 가장 나쁜 경우)
// 3. 서버 캐시·IP 제한은 run_loadtest.py 가 서버를 띄울 때 끔 (CACHE_MATCH=off, RATE_LIMIT_PER_MIN=0)
//
// 직접 실행 (보통은 run_loadtest.py 가 부름):
//   k6 run -e BASE_URL=http://127.0.0.1:8765 -e IMG_DIR=<폴더> -e VUS=4 -e DURATION=60s infra/loadtest/analyze.js
import http from 'k6/http';
import { check } from 'k6';

const BASE_URL = __ENV.BASE_URL || 'http://127.0.0.1:8765';
const IMG_DIR = __ENV.IMG_DIR;
const ACCESS_KEY = __ENV.ACCESS_KEY || '';

const names = open(`${IMG_DIR}/list.txt`).split(/\r?\n/).filter((s) => s.trim());
const files = names.map((n) => ({ name: n, data: open(`${IMG_DIR}/${n}`, 'b') }));

export const options = {
  vus: Number(__ENV.VUS || 1),
  duration: __ENV.DURATION || '60s',
  summaryTrendStats: ['avg', 'min', 'med', 'p(90)', 'p(95)', 'max'],
};

function mime(name) {
  if (name.endsWith('.png')) return 'image/png';
  if (name.endsWith('.webp')) return 'image/webp';
  return 'image/jpeg';
}

export default function () {
  const f = files[(__VU * 7 + __ITER) % files.length];
  const res = http.post(
    `${BASE_URL}/api/v1/analyze/image`,
    { file: http.file(f.data, f.name, mime(f.name)) },
    { timeout: '180s', headers: ACCESS_KEY ? { 'X-Access-Key': ACCESS_KEY } : {} },
  );
  check(res, { '200 응답': (r) => r.status === 200 });
}
