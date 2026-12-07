// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE1ALGORITHM_DEF_HPP_
#define MUELU_MISAGGREGATIONPHASE1ALGORITHM_DEF_HPP_

#include <cstdint>
#include <cstring>
#include <deque>
#include <limits>
#include <string>
#include <vector>

#include <Teuchos_Comm.hpp>
#include <Teuchos_CommHelpers.hpp>

#include <Xpetra_Map.hpp>
#include <Xpetra_Vector.hpp>

#include "MueLu_MISAggregationPhase1Algorithm_decl.hpp"

#include "MueLu_Aggregates.hpp"
#include "MueLu_Exceptions.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper.hpp"
#include "MueLu_Monitor.hpp"

namespace MueLu {

template <class LocalOrdinal, class GlobalOrdinal, class Node>
GlobalOrdinal MISAggregationPhase1Algorithm<LocalOrdinal, GlobalOrdinal, Node>::ComputePriority(GO id) {
  // MurmurHash3 finalizers. Both are bijections, so priorities are unique.
  GO priority;
  if (sizeof(GO) == 8) {
    uint64_t x;
    std::memcpy(&x, &id, sizeof(GO));
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    std::memcpy(&priority, &x, sizeof(GO));
  } else {
    static_assert(sizeof(GO) == 8 || sizeof(GO) == 4, "MISAggregationPhase1Algorithm: unsupported GlobalOrdinal size");
    uint32_t x;
    std::memcpy(&x, &id, sizeof(uint32_t));
    x ^= x >> 16;
    x *= 0x85ebca6bU;
    x ^= x >> 13;
    x *= 0xc2b2ae35U;
    x ^= x >> 16;
    std::memcpy(&priority, &x, sizeof(uint32_t));
  }
  return priority;
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase1Algorithm<LocalOrdinal, GlobalOrdinal, Node>::
    BuildAggregatesNonKokkos(const ParameterList& params, const LWGraph& graph, Aggregates& aggregates, typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatHostType& aggStat,
                             LO& numNonAggregatedNodes) const {
  Monitor m(*this, "BuildAggregatesNonKokkos");

  RCP<const MISAggregationCommHelper> helper = commHelper_;
  if (helper.is_null())
    helper = rcp(new MISAggregationCommHelper(graph));

  const LO numRows                         = graph.GetNodeNumVertices();
  const LO numCols                         = helper->GetNumOverlapVertices();
  const RCP<const Teuchos::Comm<int>> comm = graph.GetComm();
  const int myRank                         = comm->getRank();

  ArrayRCP<LO> vertex2AggId = aggregates.GetVertex2AggId()->getDataNonConst(0);
  ArrayRCP<LO> procWinner   = aggregates.GetProcWinner()->getDataNonConst(0);

  // MIS states of nodes (owned and ghosts). Only READY nodes take part in the MIS ("candidates").
  enum : LO {
    MIS_NOTCANDIDATE = 0,
    MIS_UNDECIDED    = 1,
    MIS_ROOT         = 2,
    MIS_REMOVED      = 3
  };
  ArrayRCP<LO> state(numCols, MIS_NOTCANDIDATE);
  for (LO i = 0; i < numRows; i++)
    if (aggStat[i] == READY)
      state[i] = MIS_UNDECIDED;
  helper->UpdateGhosts(state);

  auto isCandidate = [&](LO v) { return state[v] != MIS_NOTCANDIDATE; };

  // Remove all undecided nodes within distance 2 of a root (owned or ghost). Ghost states must be up to date.
  ArrayRCP<LO> nearRoot(numCols, 0);  // node is a root or has a root neighbor
  auto removeNearRoots = [&]() {
    for (LO i = 0; i < numRows; i++) {
      LO near = 0;
      if (isCandidate(i)) {
        if (state[i] == MIS_ROOT)
          near = 1;
        auto neighbors = graph.getNeighborVertices(i);
        for (int j = 0; j < neighbors.length && !near; j++)
          if (state[neighbors(j)] == MIS_ROOT)
            near = 1;
      }
      nearRoot[i] = near;
    }
    helper->UpdateGhosts(nearRoot);

    for (LO i = 0; i < numRows; i++) {
      if (state[i] != MIS_UNDECIDED)
        continue;
      bool remove    = nearRoot[i];
      auto neighbors = graph.getNeighborVertices(i);
      for (int j = 0; j < neighbors.length && !remove; j++) {
        LO neigh = neighbors(j);
        if (isCandidate(neigh) && nearRoot[neigh])
          remove = true;
      }
      if (remove)
        state[i] = MIS_REMOVED;
    }
    helper->UpdateGhosts(state);
  };

  // Global check whether any node is still undecided.
  auto anyUndecided = [&]() {
    LO numLocalUndecided = 0, numGlobalUndecided = 0;
    for (LO i = 0; i < numRows; i++)
      if (state[i] == MIS_UNDECIDED)
        numLocalUndecided++;
    Teuchos::reduceAll(*comm, Teuchos::REDUCE_MAX, numLocalUndecided, Teuchos::outArg(numGlobalUndecided));
    return numGlobalUndecided > 0;
  };

  const GO noPriority = std::numeric_limits<GO>::lowest();
  int numRounds       = 0;

  // ML_Aggregate_LabelVertices: every rank runs the sequential greedy algorithm on its nodes, but a node
  // has to wait while there is an undecided node of a rank with higher priority within distance 2.
  // Rank-interior nodes never wait.
  // "ml": as in ML, the lower rank has priority. This serializes along chains of ranks.
  // "hash": rank priorities are a hash of the rank, to avoid long chains when ranks are numbered along the domain.
  const std::string rankPriorityType = params.get<std::string>("aggregation: mis rank priority");
  TEUCHOS_TEST_FOR_EXCEPTION(rankPriorityType != "hash" && rankPriorityType != "ml", Exceptions::InvalidArgument,
                             "MISAggregationPhase1Algorithm: unknown value \"" << rankPriorityType << "\" for \"aggregation: mis rank priority\".");
  const bool mlRankPriority = (rankPriorityType == "ml");
  auto rankPriority         = [&](int rank) {
    return mlRankPriority ? -Teuchos::as<GO>(rank) : ComputePriority(Teuchos::as<GO>(rank));
  };
  const GO myRankPriority = rankPriority(myRank);
  ArrayRCP<GO> ownerPriority(numCols);
  for (LO v = 0; v < numCols; v++)
    ownerPriority[v] = rankPriority(helper->GetOwnerRank(v));

  // Without the square of the graph, paths of length 2 through a ghost node are invisible in the rows
  // of the local graph. Hence we record the owned neighbors of every ghost node.
  std::vector<LO> ghostPtr(numCols - numRows + 1, 0), ghostNeighbors;
  for (LO i = 0; i < numRows; i++) {
    auto neighbors = graph.getNeighborVertices(i);
    for (int j = 0; j < neighbors.length; j++)
      if (neighbors(j) >= numRows)
        ghostPtr[neighbors(j) - numRows + 1]++;
  }
  for (LO g = 0; g < numCols - numRows; g++)
    ghostPtr[g + 1] += ghostPtr[g];
  ghostNeighbors.resize(ghostPtr.back());
  {
    std::vector<LO> fill(ghostPtr.begin(), ghostPtr.end() - 1);
    for (LO i = 0; i < numRows; i++) {
      auto neighbors = graph.getNeighborVertices(i);
      for (int j = 0; j < neighbors.length; j++)
        if (neighbors(j) >= numRows)
          ghostNeighbors[fill[neighbors(j) - numRows]++] = i;
    }
  }

  ArrayRCP<GO> maxOwnerPriority1(numCols, noPriority);  // max priority of the owners of undecided nodes within distance 1
  std::vector<bool> eligible(numRows, false);
  std::deque<LO> preferred;
  std::vector<bool> isPreferred(numRows, false);
  std::vector<LO> visited(numCols, -1);
  std::vector<LO> frontier, nextFrontier;

  auto selectRoot = [&](LO root) {
    state[root]   = MIS_ROOT;
    visited[root] = root;
    frontier.assign(1, root);
    // Remove nodes at distance 1 and 2. Nodes at distance 3 can be roots and are preferred next.
    // (Removing ghosts only affects the local copy; the owner removes them after the next ghost update.)
    for (int depth = 1; depth <= 3; depth++) {
      nextFrontier.clear();
      auto visit = [&](LO neigh) {
        if (!isCandidate(neigh) || visited[neigh] == root)
          return;
        visited[neigh] = root;
        if (depth <= 2) {
          if (state[neigh] == MIS_UNDECIDED)
            state[neigh] = MIS_REMOVED;
          nextFrontier.push_back(neigh);
        } else if (neigh < numRows && state[neigh] == MIS_UNDECIDED && !isPreferred[neigh]) {
          preferred.push_back(neigh);
          isPreferred[neigh] = true;
        }
      };
      for (LO v : frontier) {
        if (v < numRows) {
          auto neighbors = graph.getNeighborVertices(v);
          for (int j = 0; j < neighbors.length; j++)
            visit(neighbors(j));
        } else {
          for (LO k = ghostPtr[v - numRows]; k < ghostPtr[v - numRows + 1]; k++)
            visit(ghostNeighbors[k]);
        }
      }
      frontier.swap(nextFrontier);
    }
  };

  while (anyUndecided()) {
    numRounds++;

    for (LO i = 0; i < numRows; i++) {
      GO maxPrio = noPriority;
      if (isCandidate(i)) {
        if (state[i] == MIS_UNDECIDED)
          maxPrio = myRankPriority;
        auto neighbors = graph.getNeighborVertices(i);
        for (int j = 0; j < neighbors.length; j++) {
          LO neigh = neighbors(j);
          if (state[neigh] == MIS_UNDECIDED && ownerPriority[neigh] > maxPrio)
            maxPrio = ownerPriority[neigh];
        }
      }
      maxOwnerPriority1[i] = maxPrio;
    }
    helper->UpdateGhosts(maxOwnerPriority1);

    // A node may be selected if no node of a rank with higher priority is undecided within distance 2.
    for (LO i = 0; i < numRows; i++) {
      bool ok = (state[i] == MIS_UNDECIDED) && maxOwnerPriority1[i] <= myRankPriority;
      if (ok) {
        auto neighbors = graph.getNeighborVertices(i);
        for (int j = 0; j < neighbors.length && ok; j++) {
          LO neigh = neighbors(j);
          if (isCandidate(neigh) && maxOwnerPriority1[neigh] > myRankPriority)
            ok = false;
        }
      }
      eligible[i] = ok;
    }

    // Sequential greedy algorithm: natural ordering, but preferred nodes first.
    std::deque<LO> deferred;
    for (LO i = 0; i < numRows; i++) {
      while (!preferred.empty()) {
        LO v = preferred.front();
        preferred.pop_front();
        if (state[v] != MIS_UNDECIDED) {
          isPreferred[v] = false;
        } else if (eligible[v]) {
          isPreferred[v] = false;
          selectRoot(v);
        } else {
          deferred.push_back(v);
        }
      }
      if (state[i] == MIS_UNDECIDED && eligible[i])
        selectRoot(i);
    }
    preferred.swap(deferred);

    helper->UpdateGhosts(state);
    removeNearRoots();
  }

  // Build aggregates: each root and its candidate neighbors. Neighbors may be ghosts, in which case
  // the owner arbitrates. (With a symmetric graph there are no conflicts since roots are at distance >= 3.)
  LO numLocalAggregates = aggregates.GetNumAggregates();
  ArrayRCP<LO> claim(numCols, -1);  // local aggregate id this rank wants to assign
  for (LO i = 0; i < numRows; i++) {
    if (state[i] != MIS_ROOT)
      continue;
    LO aggIndex = numLocalAggregates++;
    aggregates.SetIsRoot(i);
    claim[i]       = aggIndex;
    auto neighbors = graph.getNeighborVertices(i);
    for (int j = 0; j < neighbors.length; j++) {
      LO neigh = neighbors(j);
      if (isCandidate(neigh) && state[neigh] != MIS_ROOT && claim[neigh] == -1)
        claim[neigh] = aggIndex;
    }
  }
  aggregates.SetNumAggregates(numLocalAggregates);

  // Step 1: owners learn the largest rank claiming each of their nodes.
  ArrayRCP<LO> contribution(numCols, 0);
  ArrayRCP<LO> remote(numRows, 0);
  for (LO v = numRows; v < numCols; v++)
    if (claim[v] >= 0)
      contribution[v] = myRank + 1;
  helper->GatherFromGhosts(contribution, Xpetra::ABSMAX, remote);

  ArrayRCP<LO> winner(numCols, -1);
  for (LO i = 0; i < numRows; i++) {
    if (state[i] == MIS_ROOT)
      winner[i] = myRank;
    else
      winner[i] = std::max(remote[i] - 1, claim[i] >= 0 ? myRank : -1);
  }
  helper->UpdateGhosts(winner);

  // Step 2: the winning rank tells the owner its local aggregate id.
  for (LO v = numRows; v < numCols; v++)
    contribution[v] = (claim[v] >= 0 && winner[v] == myRank) ? claim[v] + 1 : 0;
  helper->GatherFromGhosts(contribution, Xpetra::ADD, remote);

  for (LO i = 0; i < numRows; i++) {
    if (winner[i] < 0)
      continue;
    if (winner[i] == myRank)
      vertex2AggId[i] = claim[i];
    else
      vertex2AggId[i] = remote[i] - 1;
    procWinner[i] = winner[i];
    if (aggStat[i] == READY) {
      aggStat[i] = AGGREGATED;
      numNonAggregatedNodes--;
    }
  }
  helper->UpdateAggregateGhosts(aggregates);

  this->GetOStream(Statistics1) << "  MIS root selection: " << numRounds << " round(s)" << std::endl;
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase1Algorithm<LocalOrdinal, GlobalOrdinal, Node>::
    BuildAggregates(const ParameterList& /* params */,
                    const LWGraph_kokkos& /* graph */,
                    Aggregates& /* aggregates */,
                    typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatType& /* aggStat */,
                    LO& /* numNonAggregatedNodes */) const {
  throw Exceptions::RuntimeError("MISAggregationPhase1Algorithm: only the host version (LWGraph) is implemented.");
}

}  // namespace MueLu

#endif /* MUELU_MISAGGREGATIONPHASE1ALGORITHM_DEF_HPP_ */
