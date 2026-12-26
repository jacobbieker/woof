// Oracle driver for woof.hex.flood.hand (the EF5 method): EF5's own basin
// carving (BasicGrids.cpp CarveBasin), the channel flag of its kinematic
// routing (KinematicRoute.cpp InitializeModel, fac > th) and its simple
// inundation (SimpleInundation.cpp), compiled unmodified from HyDROSLab/EF5
// at the pin build_hand.sh checks.  EF5 is released into the public domain
// (the Unlicense).
//
// The driver does what EF5's Simulator does for one task with
// inundation=simpleinundation (LoadBasicGrids, LAEA projection, CarveBasin,
// InitializeModel of the routing and then of the inundation model, then
// Inundation(currentQ, currentDepth) for each discharge field) and dumps every
// word.  As in the CREST oracle, every node gets its own parameter set (a
// fresh gauge object per node carries that node's values through EF5's scalar
// InitializeParameters path), and the discharge fields are given directly.
//
// usage: hand_harness CASE_DIR   (reads case.txt, dem/ddm/fam.asc,
//        params.bin, discharge.bin; writes nodes.bin, depth.bin)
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
#include "GaugeConfigSection.h"
#include "GaugeMap.h"
#include "KinematicRoute.h"
#include "LAEAProjection.h"
#include "SimpleInundation.h"
#undef private

// Link stubs for EF5 entry points the compiled sources reference only from
// state I/O, gauge time series and the GeoTIFF readers, none of which the
// driver calls (each exits if called).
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
    fprintf(stderr, "usage: hand_harness CASE_DIR\n");
    return 2;
  }
  const char *dir = argv[1];
  char esri[16] = "false", self[16] = "false";
  long flows = 0;
  std::vector<long> outX, outY;
  FILE *cf = fopen(path(dir, "case.txt").c_str(), "r");
  if (!cf) {
    return 3;
  }
  char key[64];
  while (fscanf(cf, "%63s", key) == 1) {
    if (!strcmp(key, "flows")) {
      if (fscanf(cf, "%ld", &flows) != 1) return 3;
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

  const int nR = PARAM_KINEMATIC_QTY, nI = PARAM_SI_QTY;
  std::vector<float> defaultWB(PARAM_CREST_QTY, 0.0f), defaultR(nR, 0.0f);
  std::map<GaugeConfigSection *, float *> inWB, outWB, inR, outR;
  std::vector<GridNode> nodes;
  GaugeMap gaugeMap;
  CarveBasin(basin, &nodes, &inWB, &outWB, &gaugeMap, defaultWB.data(), &inR, &outR,
             defaultR.data(), NULL, NULL, NULL, NULL, NULL, NULL);
  size_t n = nodes.size();
  if (n == 0) {
    return 5;
  }

  // Per-node parameter sets from the per-cell params.bin
  // (float32 [ny][nx][nR + nI], kinematic routing first).
  long ny = g_DEM->numRows, nx = g_DEM->numCols;
  std::vector<float> cellParams((size_t)(ny * nx * (nR + nI)));
  FILE *pf = fopen(path(dir, "params.bin").c_str(), "rb");
  if (!pf || fread(cellParams.data(), sizeof(float), cellParams.size(), pf) != cellParams.size()) {
    return 6;
  }
  fclose(pf);
  std::map<GaugeConfigSection *, float *> nodeR, nodeI;
  std::vector<float> nodeParams(n * (nR + nI));
  for (size_t i = 0; i < n; i++) {
    char gname[32];
    snprintf(gname, sizeof(gname), "node%zu", i);
    GaugeConfigSection *gauge = new GaugeConfigSection(gname);
    nodes[i].gauge = gauge;
    const float *src = &cellParams[(size_t)((nodes[i].y * nx + nodes[i].x) * (nR + nI))];
    std::copy(src, src + nR + nI, &nodeParams[i * (nR + nI)]);
    nodeR[gauge] = &nodeParams[i * (nR + nI)];
    nodeI[gauge] = &nodeParams[i * (nR + nI) + nR];
  }
  std::vector<FloatGrid *> gridsR(nR, (FloatGrid *)NULL), gridsI(nI, (FloatGrid *)NULL);

  KWRoute kw;
  SimpleInundation si;
  kw.InitializeModel(&nodes, &nodeR, &gridsR);
  si.InitializeModel(&nodes, &nodeI, &gridsI);

  FILE *nf = fopen(path(dir, "nodes.bin").c_str(), "wb");
  for (size_t i = 0; i < n; i++) {
    GridNode *node = &nodes[i];
    InundationGridNode *c = &si.iNodes[i];
    long ds = node->downStreamNode == INVALID_DOWNSTREAM_NODE ? -1 : (long)node->downStreamNode;
    long ints[6] = {node->x, node->y, ds, node->fac, node->channelGridCell ? 1 : 0, (long)c->channelIndex};
    float floats[5] = {c->elevation, c->elevationChannel, c->elevDiff, c->params[PARAM_SI_ALPHA],
                       c->params[PARAM_SI_BETA]};
    put(nf, ints, sizeof(ints));
    put(nf, floats, sizeof(floats));
  }
  fclose(nf);

  // Discharge fields: float32 [flows][ny][nx], m3/s, sampled at the nodes
  // (EF5's currentQ, one value per node).
  std::vector<float> fields((size_t)(flows * ny * nx));
  FILE *qf = fopen(path(dir, "discharge.bin").c_str(), "rb");
  if (!qf || fread(fields.data(), sizeof(float), fields.size(), qf) != fields.size()) {
    return 7;
  }
  fclose(qf);
  std::vector<float> Q(n, 0.0f), depth(n, 0.0f);
  FILE *df = fopen(path(dir, "depth.bin").c_str(), "wb");
  for (long f = 0; f < flows; f++) {
    for (size_t i = 0; i < n; i++) {
      Q[i] = fields[(size_t)(f * ny * nx) + (size_t)(nodes[i].y * nx + nodes[i].x)];
    }
    si.Inundation(&Q, &depth);
    put(df, depth.data(), n * sizeof(float));
  }
  fclose(df);
  printf("nodes %zu flows %ld\n", n, flows);
  return 0;
}
