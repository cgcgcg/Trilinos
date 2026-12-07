// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE1ALGORITHM_DECL_HPP_
#define MUELU_MISAGGREGATIONPHASE1ALGORITHM_DECL_HPP_

#include "MueLu_ConfigDefs.hpp"
#include "MueLu_AggregationAlgorithmBase.hpp"
#include "MueLu_MISAggregationPhase1Algorithm_fwd.hpp"

#include "MueLu_Aggregates_fwd.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper_fwd.hpp"

namespace MueLu {
/*!
  @class MISAggregationPhase1Algorithm class.
  @brief Build aggregates around the roots of a distributed distance-2 maximal independent set.
  @ingroup Aggregation

  ### Idea ###
  This is the first phase of ML's ML_Aggregate_CoarsenMIS. A set of root nodes is selected such
  that any two roots are at least distance 3 apart in the graph (restricted to nodes in state READY),
  i.e. the roots form a maximal independent set of the square of the graph. Each root and all of its
  READY neighbors then form an aggregate. Since the roots are at distance 3 or more, every node is the
  neighbor of at most one root. Aggregates may contain nodes owned by other ranks.

  Unlike ML, the square of the graph is never formed. Distance-2 information is obtained from two
  rounds of distance-1 propagation with a ghost exchange in between.

  Root selection follows ML_Aggregate_LabelVertices:
  every rank runs the sequential greedy algorithm on its nodes (natural ordering, but nodes at distance 3
  from a newly selected root are preferred, which mimics the sequential MIS and gives well packed
  aggregates). A node has to wait while an undecided node owned by a rank with higher priority is within
  distance 2. Rank-interior nodes therefore never wait. The priority of ranks is controlled by
  "aggregation: mis rank priority": with "ml" (default), the lower rank has priority as in ML, which
  serializes along chains of ranks; with "hash", rank priorities are a hash of the rank.

  ### Comments ###
  Only nodes with state READY are changed to AGGREGATED.
  This phase requires communication and must be called on all ranks.
*/

template <class LocalOrdinal  = DefaultLocalOrdinal,
          class GlobalOrdinal = DefaultGlobalOrdinal,
          class Node          = DefaultNode>
class MISAggregationPhase1Algorithm : public MueLu::AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node> {
#undef MUELU_MISAGGREGATIONPHASE1ALGORITHM_SHORT
#include "MueLu_UseShortNamesOrdinal.hpp"

 public:
  //! @name Constructors/Destructors.
  //@{

  //! Constructor. If no communication helper is given, it is built from the graph.
  MISAggregationPhase1Algorithm(const RCP<const MISAggregationCommHelper>& commHelper = Teuchos::null)
    : commHelper_(commHelper) {}

  //! Destructor.
  virtual ~MISAggregationPhase1Algorithm() {}

  //@}

  //! @name Aggregation methods.
  //@{

  /*! @brief Coupled aggregation. */
  void BuildAggregatesNonKokkos(const ParameterList& params, const LWGraph& graph, Aggregates& aggregates, typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatHostType& aggStat, LO& numNonAggregatedNodes) const;

  //! Not implemented, throws.
  void BuildAggregates(const ParameterList& params,
                       const LWGraph_kokkos& graph,
                       Aggregates& aggregates,
                       typename AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node>::AggStatType& aggStat,
                       LO& numNonAggregatedNodes) const;
  //@}

  //! Priority of a rank in the root selection (a bijective hash).
  static GO ComputePriority(GO id);

  std::string description() const { return "MIS Phase 1 (distributed MIS roots)"; }

 private:
  RCP<const MISAggregationCommHelper> commHelper_;
};

}  // namespace MueLu

#define MUELU_MISAGGREGATIONPHASE1ALGORITHM_SHORT

#endif /* MUELU_MISAGGREGATIONPHASE1ALGORITHM_DECL_HPP_ */
