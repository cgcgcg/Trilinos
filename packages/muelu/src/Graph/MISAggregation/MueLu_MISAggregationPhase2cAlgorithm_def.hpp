// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE2CALGORITHM_DEF_HPP_
#define MUELU_MISAGGREGATIONPHASE2CALGORITHM_DEF_HPP_

#include <vector>

#include <Xpetra_Vector.hpp>

#include "MueLu_MISAggregationPhase2cAlgorithm_decl.hpp"

#include "MueLu_Aggregates.hpp"
#include "MueLu_Exceptions.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper.hpp"
#include "MueLu_Monitor.hpp"

namespace MueLu {

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase2cAlgorithm<LocalOrdinal, GlobalOrdinal, Node>::
    BuildAggregatesNonKokkos(const ParameterList& /* params */, const LWGraph& graph, Aggregates& aggregates, typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatHostType& aggStat,
                             LO& numNonAggregatedNodes) const {
  Monitor m(*this, "BuildAggregatesNonKokkos");

  RCP<const MISAggregationCommHelper> helper = commHelper_;
  if (helper.is_null())
    helper = rcp(new MISAggregationCommHelper(graph));

  const LO numRows = graph.GetNodeNumVertices();
  const int myRank = graph.GetComm()->getRank();

  ArrayRCP<LO> vertex2AggId = aggregates.GetVertex2AggId()->getDataNonConst(0);
  ArrayRCP<LO> procWinner   = aggregates.GetProcWinner()->getDataNonConst(0);

  struct Candidate {
    int rank;
    LO agg;
    LO count;
  };
  std::vector<Candidate> candidates;

  for (LO i = 0; i < numRows; i++) {
    if (aggStat[i] != READY)
      continue;

    // Collect adjacent aggregates whose owner can see node i.
    candidates.clear();
    auto neighbors = graph.getNeighborVertices(i);
    for (int j = 0; j < neighbors.length; j++) {
      LO neigh = neighbors(j);
      if (neigh == i)
        continue;
      int rank = procWinner[neigh];
      if (rank == MUELU_UNASSIGNED || (rank != myRank && !helper->IsGhostedOn(i, rank)))
        continue;
      LO agg     = vertex2AggId[neigh];
      bool found = false;
      for (auto& c : candidates)
        if (c.rank == rank && c.agg == agg) {
          c.count++;
          found = true;
          break;
        }
      if (!found)
        candidates.push_back({rank, agg, 1});
    }
    if (candidates.empty())
      continue;

    size_t best = 0;
    for (size_t k = 1; k < candidates.size(); k++)
      if (candidates[k].count > candidates[best].count)
        best = k;

    aggStat[i]      = AGGREGATED;
    vertex2AggId[i] = candidates[best].agg;
    procWinner[i]   = candidates[best].rank;
    numNonAggregatedNodes--;
  }

  helper->UpdateAggregateGhosts(aggregates);
}

template <class LocalOrdinal, class GlobalOrdinal, class Node>
void MISAggregationPhase2cAlgorithm<LocalOrdinal, GlobalOrdinal, Node>::
    BuildAggregates(const ParameterList& /* params */,
                    const LWGraph_kokkos& /* graph */,
                    Aggregates& /* aggregates */,
                    typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatType& /* aggStat */,
                    LO& /* numNonAggregatedNodes */) const {
  throw Exceptions::RuntimeError("MISAggregationPhase2cAlgorithm: only the host version (LWGraph) is implemented.");
}

}  // namespace MueLu

#endif /* MUELU_MISAGGREGATIONPHASE2CALGORITHM_DEF_HPP_ */
