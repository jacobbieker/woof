// Oracle driver for woof.hex.flood.crest: EF5's own basin carving
// (BasicGrids.cpp CarveBasin), CREST water balance (CRESTModel.cpp) and its
// kinematic-wave (KinematicRoute.cpp) and linear-reservoir (LinearRoute.cpp)
// routing, compiled unmodified from HyDROSLab/EF5 at the pin build_crest.sh
// checks.  EF5 is released into the public domain (the Unlicense).
//
// The driver does what EF5's Simulator does for one task (LoadBasicGrids,
// LAEA projection, CarveBasin, InitializeModel of the water balance and the
// routing, then per step WaterBalance followed by Route) and dumps every
// state word.  Two things differ from a control-file run, both outside the
// ported code: every node is given its own parameter set (EF5 copies a
// gauge's set to every node of its basin; here a fresh gauge object per node
// carries that node's values through the same scalar InitializeParameters
// path), and states start from InitializeParameters (no state grids).
//
// usage: crest_harness CASE_DIR   (reads case.txt, dem/ddm/fam.asc,
//        params.bin, forcing.bin; writes nodes.bin, steps.bin)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stack>
#include <string>
#include <vector>
#include <algorithm>
#include <ctime>

#define private public
#include "BasicConfigSection.h"
#include "BasicGrids.h"
#include "BasinConfigSection.h"
#include "CRESTModel.h"
#include "GaugeConfigSection.h"
#include "GaugeMap.h"
#include "KinematicRoute.h"
#include "LAEAProjection.h"
#include "LinearRoute.h"
#undef private

// Link stubs for EF5 entry points the compiled sources reference only from
// state I/O (InitializeStates / SaveStates), gauge time series and the
// GeoTIFF readers, none of which the driver calls (each exits if called).
#include "DatedName.h"
#include "GridWriterFull.h"
#include "TifGrid.h"
#include "TimeSeries.h"
#include "TimeVar.h"
static void stub(const char *name) {
  fprintf(stderr, "oracle stub %s called\n", name);
  exit(9);
}
FloatGrid *ReadFloatTifGrid(const char *) { stub("ReadFloatTifGrid"); return NULL; }
void WriteFloatTifGrid(const char *, FloatGrid *, const char *, const char *, const char *) {
  stub("WriteFloatTifGrid");
}
void DatedName::SetNameStr(const char *) { stub("DatedName"); }
bool DatedName::ProcessNameLoose(TimeUnit *) { stub("DatedName"); return false; }
void DatedName::UpdateName(tm *) { stub("DatedName"); }
void GridWriterFull::WriteGrid(std::vector<GridNode> *, std::vector<float> *, const char *, bool) {
  stub("GridWriterFull");
}
tm *TimeVar::GetTM() { stub("TimeVar"); return NULL; }
float TimeSeries::GetValueAtTime(TimeVar *) { stub("TimeSeries"); return 0; }
float TimeSeries::GetValueNearTime(TimeVar *, time_t) { stub("TimeSeries"); return 0; }
void TimeSeries::LoadTimeSeries(char *) { stub("TimeSeries"); }
void TimeSeries::PutValueAtTime(char *, float) { stub("TimeSeries"); }

static std::string path(const char *dir, const char *name) {
  return std::string(dir) + "/" + name;
}

static void put(FILE *fp, const void *p, size_t bytes) {
  if (fwrite(p, 1, bytes, fp) != bytes) {
    fprintf(stderr, "short write\n");
    exit(8);
  }
}

int main(int argc, char **argv) {
  if (argc != 2) {
    fprintf(stderr, "usage: crest_harness CASE_DIR\n");
    return 2;
  }
  const char *dir = argv[1];
  char routing[16] = "", esri[16] = "false", self[16] = "false";
  long steps = 0;
  unsigned long dtSeconds = 0;
  std::vector<long> outX, outY;
  FILE *cf = fopen(path(dir, "case.txt").c_str(), "r");
  if (!cf) {
    return 3;
  }
  char key[64];
  while (fscanf(cf, "%63s", key) == 1) {
    if (!strcmp(key, "routing")) {
      if (fscanf(cf, "%15s", routing) != 1) return 3;
    } else if (!strcmp(key, "steps")) {
      if (fscanf(cf, "%ld", &steps) != 1) return 3;
    } else if (!strcmp(key, "dt_seconds")) {
      if (fscanf(cf, "%lu", &dtSeconds) != 1) return 3;
    } else if (!strcmp(key, "esriddm")) {
      if (fscanf(cf, "%15s", esri) != 1) return 3;
    } else if (!strcmp(key, "selffam")) {
      if (fscanf(cf, "%15s", self) != 1) return 3;
    } else if (!strcmp(key, "outlet")) {
      long x, y;
      if (fscanf(cf, "%ld %ld", &x, &y) != 2) return 3;
      outX.push_back(x);
      outY.push_back(y);
    } else {
      fprintf(stderr, "unknown case key %s\n", key);
      return 3;
    }
  }
  fclose(cf);
  bool kinematic = !strcmp(routing, "kw");
  if (!kinematic && strcmp(routing, "lr")) {
    return 3;
  }

  // [Basic] section: the three grids as ESRI ASCII, LAEA, the DDM coding.
  g_basicConfig = new BasicConfigSection();
  char k[64], v[512];
  const char *pairs[][2] = {{"dem", "dem.asc"}, {"ddm", "ddm.asc"}, {"fam", "fam.asc"}};
  for (int i = 0; i < 3; i++) {
    strcpy(k, pairs[i][0]);
    strcpy(v, path(dir, pairs[i][1]).c_str());
    g_basicConfig->ProcessKeyValue(k, v);
  }
  strcpy(k, "proj"); strcpy(v, "laea"); g_basicConfig->ProcessKeyValue(k, v);
  strcpy(k, "esriddm"); strcpy(v, esri); g_basicConfig->ProcessKeyValue(k, v);
  strcpy(k, "selffam"); strcpy(v, self); g_basicConfig->ProcessKeyValue(k, v);
  if (!LoadBasicGrids()) {
    return 4;
  }
  g_Projection = new LAEAProjection();
  g_Projection->SetCellSize(g_DEM->cellSize);

  char basinName[] = "basin";
  BasinConfigSection *basin = new BasinConfigSection(basinName);
  for (size_t g = 0; g < outX.size(); g++) {
    char gname[32];
    snprintf(gname, sizeof(gname), "outlet%zu", g);
    GaugeConfigSection *gauge = new GaugeConfigSection(gname);
    gauge->SetCellX(outX[g]);
    gauge->SetCellY(outY[g]);
    basin->GetGauges()->push_back(gauge);
  }

  const int nWB = PARAM_CREST_QTY;
  const int nR = kinematic ? PARAM_KINEMATIC_QTY : PARAM_LINEAR_QTY;
  std::vector<float> defaultWB(nWB, 0.0f), defaultR(nR, 0.0f);
  std::map<GaugeConfigSection *, float *> inWB, outWB, inR, outR;
  std::vector<GridNode> nodes;
  GaugeMap gaugeMap;
  CarveBasin(basin, &nodes, &inWB, &outWB, &gaugeMap, defaultWB.data(), &inR, &outR,
             defaultR.data(), NULL, NULL, NULL, NULL, NULL, NULL);
  size_t n = nodes.size();
  if (n == 0) {
    return 5;
  }

  // Per-node parameter sets, read from the per-cell params.bin
  // (float32 [ny][nx][nWB + nR], water balance first).
  long ny = g_DEM->numRows, nx = g_DEM->numCols;
  std::vector<float> cellParams((size_t)(ny * nx * (nWB + nR)));
  FILE *pf = fopen(path(dir, "params.bin").c_str(), "rb");
  if (!pf || fread(cellParams.data(), sizeof(float), cellParams.size(), pf) != cellParams.size()) {
    return 6;
  }
  fclose(pf);
  std::map<GaugeConfigSection *, float *> nodeWB, nodeR;
  std::vector<float> nodeParams(n * (nWB + nR));
  for (size_t i = 0; i < n; i++) {
    char gname[32];
    snprintf(gname, sizeof(gname), "node%zu", i);
    GaugeConfigSection *gauge = new GaugeConfigSection(gname);
    nodes[i].gauge = gauge;
    const float *src = &cellParams[(size_t)((nodes[i].y * nx + nodes[i].x) * (nWB + nR))];
    std::copy(src, src + nWB + nR, &nodeParams[i * (nWB + nR)]);
    nodeWB[gauge] = &nodeParams[i * (nWB + nR)];
    nodeR[gauge] = &nodeParams[i * (nWB + nR) + nWB];
  }
  std::vector<FloatGrid *> gridsWB(nWB, (FloatGrid *)NULL), gridsR(nR, (FloatGrid *)NULL);

  CRESTModel crest;
  KWRoute kw;
  LRRoute lr;
  RoutingModel *route = kinematic ? (RoutingModel *)&kw : (RoutingModel *)&lr;
  crest.InitializeModel(&nodes, &nodeWB, &gridsWB);
  route->InitializeModel(&nodes, &nodeR, &gridsR);

  FILE *nf = fopen(path(dir, "nodes.bin").c_str(), "wb");
  for (size_t i = 0; i < n; i++) {
    GridNode *node = &nodes[i];
    long ds = node->downStreamNode == INVALID_DOWNSTREAM_NODE ? -1 : (long)node->downStreamNode;
    long ints[5] = {node->x, node->y, ds, node->fac, node->channelGridCell ? 1 : 0};
    float floats[4] = {node->slope, node->horLen, node->area, node->contribArea};
    put(nf, ints, sizeof(ints));
    put(nf, floats, sizeof(floats));
  }
  fclose(nf);

  // Forcing: float32 [steps][2][ny][nx], precipitation then PET, mm/h.
  std::vector<float> forcing((size_t)(steps * 2 * ny * nx));
  FILE *ff = fopen(path(dir, "forcing.bin").c_str(), "rb");
  if (!ff || fread(forcing.data(), sizeof(float), forcing.size(), ff) != forcing.size()) {
    return 7;
  }
  fclose(ff);

  float stepHours = dtSeconds / 3600.0f;  // Simulator: GetTimeInSec() / 3600.0f
  std::vector<float> precip(n), pet(n), FF(n, 0.0f), SF(n, 0.0f), SM(n, 0.0f), Q(n, 0.0f);
  FILE *sf = fopen(path(dir, "steps.bin").c_str(), "wb");
  for (long s = 0; s < steps; s++) {
    for (size_t i = 0; i < n; i++) {
      size_t cell = (size_t)(nodes[i].y * nx + nodes[i].x);
      precip[i] = forcing[(size_t)((s * 2 + 0) * ny * nx) + cell];
      pet[i] = forcing[(size_t)((s * 2 + 1) * ny * nx) + cell];
    }
    crest.WaterBalance(stepHours, &precip, &pet, &FF, &SF, &SM);
    // after the water balance: soil moisture, the per-cell excess split and
    // ET, the soil-moisture percentage, and the routing inputs
    for (size_t i = 0; i < n; i++) {
      CRESTGridNode *c = &crest.crestNodes[i];
      put(sf, &c->states[STATE_CREST_SM], 4);
      put(sf, c->excess, 16);
      put(sf, &c->actET, 8);
      put(sf, &SM[i], 4);
      put(sf, &FF[i], 4);
      put(sf, &SF[i], 4);
    }
    route->Route(stepHours, &FF, &SF, &Q);
    for (size_t i = 0; i < n; i++) {
      put(sf, &FF[i], 4);
      put(sf, &SF[i], 4);
      put(sf, &Q[i], 4);
      if (kinematic) {
        KWGridNode *c = &kw.kwNodes[i];
        put(sf, c->states, 12);
        long t0 = c->routeNode[0][KW_LAYER_INTERFLOW] ? (long)c->routeNode[0][KW_LAYER_INTERFLOW]->index : -1;
        long t1 = c->routeNode[1][KW_LAYER_INTERFLOW] ? (long)c->routeNode[1][KW_LAYER_INTERFLOW]->index : -1;
        put(sf, &t0, 8);
        put(sf, &t1, 8);
        put(sf, &c->routeAmount[0][KW_LAYER_INTERFLOW], 8);
        put(sf, &c->routeAmount[1][KW_LAYER_INTERFLOW], 8);
        put(sf, &c->nexTime[KW_LAYER_INTERFLOW], 8);
      } else {
        LRGridNode *c = &lr.lrNodes[i];
        put(sf, c->reservoirs, 16);
        for (int layer = 0; layer < LR_LAYER_QTY; layer++) {
          for (int slot = 0; slot < 2; slot++) {
            long t = c->routeNode[slot][layer] ? (long)c->routeNode[slot][layer]->index : -1;
            put(sf, &t, 8);
            put(sf, &c->routeAmount[slot][layer], 8);
          }
          put(sf, &c->nexTime[layer], 8);
        }
      }
    }
  }
  fclose(sf);
  printf("nodes %zu steps %ld routing %s\n", n, steps, routing);
  return 0;
}
