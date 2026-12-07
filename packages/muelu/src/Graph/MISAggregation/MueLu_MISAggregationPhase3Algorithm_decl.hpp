// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONPHASE3ALGORITHM_DECL_HPP_
#define MUELU_MISAGGREGATIONPHASE3ALGORITHM_DECL_HPP_

#include "MueLu_ConfigDefs.hpp"
#include "MueLu_AggregationAlgorithmBase.hpp"
#include "MueLu_MISAggregationPhase3Algorithm_fwd.hpp"

#include "MueLu_Aggregates_fwd.hpp"
#include "MueLu_LWGraph.hpp"
#include "MueLu_MISAggregationCommHelper_fwd.hpp"

namespace MueLu {
/*!
  @class MISAggregationPhase3Algorithm class.
  @brief Handle leftover nodes. Try to avoid singletons.
  @ingroup Aggregation

  ### Idea ###
  Step 4 of ML's ML_Aggregate_Phase2_3_Cleanup. A leftover node first tries to form a new aggregate
  with all of its unaggregated on-rank neighbors. Otherwise it joins an adjacent aggregate owned by this
  rank, or else an adjacent aggregate owned by another rank which has the node in its overlapping map.
  Only if all of this fails a singleton aggregate is created. (ML puts such nodes into aggregate 0
  if the nullspace dimension is larger than the number of PDEs, even if aggregate 0 is not adjacent.
  This is not done here.)

  ### Comments ###
  Only nodes with state READY are changed to AGGREGATED.
  This phase requires communication and must be called on all ranks.
*/

template <class LocalOrdinal  = DefaultLocalOrdinal,
          class GlobalOrdinal = DefaultGlobalOrdinal,
          class Node          = DefaultNode>
class MISAggregationPhase3Algorithm : public MueLu::AggregationAlgorithmBase<LocalOrdinal, GlobalOrdinal, Node> {
#undef MUELU_MISAGGREGATIONPHASE3ALGORITHM_SHORT
#include "MueLu_UseShortNamesOrdinal.hpp"

 public:
  //! @name Constructors/Destructors.
  //@{

  //! Constructor. If no communication helper is given, it is built from the graph.
  MISAggregationPhase3Algorithm(const RCP<const MISAggregationCommHelper>& commHelper = Teuchos::null)
    : commHelper_(commHelper) {}

  //! Destructor.
  virtual ~MISAggregationPhase3Algorithm() {}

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

  std::string description() const { return "MIS Phase 3 (cleanup)"; }

 private:
  RCP<const MISAggregationCommHelper> commHelper_;
};

}  // namespace MueLu

#define MUELU_MISAGGREGATIONPHASE3ALGORITHM_SHORT

#endif /* MUELU_MISAGGREGATIONPHASE3ALGORITHM_DECL_HPP_ */
