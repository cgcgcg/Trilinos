// @HEADER
// *****************************************************************************
//        MueLu: A package for multigrid based preconditioning
//
// Copyright 2012 NTESS and the MueLu contributors.
// SPDX-License-Identifier: BSD-3-Clause
// *****************************************************************************
// @HEADER

#ifndef MUELU_MISAGGREGATIONCOMMHELPER_DECL_HPP_
#define MUELU_MISAGGREGATIONCOMMHELPER_DECL_HPP_

#include <Xpetra_Import_fwd.hpp>
#include <Xpetra_Map_fwd.hpp>
#include <Xpetra_Vector_fwd.hpp>

#include "MueLu_ConfigDefs.hpp"
#include "MueLu_BaseClass.hpp"
#include "MueLu_MISAggregationCommHelper_fwd.hpp"

#include "MueLu_Aggregates_fwd.hpp"
#include "MueLu_LWGraph.hpp"

namespace MueLu {

/*!
  @class MISAggregationCommHelper
  @brief Communication kernels shared by the MIS aggregation phases.

  The MIS aggregation phases work on arrays which are indexed by the local ids of the graph's
  import (overlapping) map. The first GetNodeNumVertices() entries are owned by this rank, the
  remaining entries are ghost copies of vertices owned by other ranks.

  The owner of a vertex is always authoritative for its value. Ghost copies are refreshed with
  UpdateGhosts(). Ranks which want to change the value of a vertex they do not own (e.g. a root
  claiming a ghost neighbor for its aggregate) send a contribution to the owner with
  GatherFromGhosts(); the owner decides and then updates all ghost copies.

  This replaces the hand-rolled send/receive lists, the "-100-procId" encoding and the
  "communicate twice" logic of ML's ML_aggr_index_communicate().

  @ingroup Aggregation
*/
template <class LocalOrdinal  = DefaultLocalOrdinal,
          class GlobalOrdinal = DefaultGlobalOrdinal,
          class Node          = DefaultNode>
class MISAggregationCommHelper : public BaseClass {
#undef MUELU_MISAGGREGATIONCOMMHELPER_SHORT
#include "MueLu_UseShortNamesOrdinal.hpp"

 public:
  //! @name Constructors/Destructors.
  //@{

  //! Constructor. Builds the importer from the unique (domain) map to the overlapping (import) map of the graph.
  MISAggregationCommHelper(const LWGraph& graph);

  //! Destructor.
  virtual ~MISAggregationCommHelper() {}

  //@}

  //! @name Communication
  //@{

  //! Overwrite ghost entries of @c data (length GetNumOverlapVertices()) with the owners' values.
  void UpdateGhosts(const ArrayRCP<LO>& data) const;

  //! Overwrite ghost entries of @c data (length GetNumOverlapVertices()) with the owners' values.
  void UpdateGhosts(const ArrayRCP<GO>& data) const;

  /*! @brief Combine ghost contributions on the owning rank.

    The ghost entries of @c ghostContrib are sent to the owner of the respective vertex and combined
    with @c mode (Xpetra::ADD or Xpetra::ABSMAX). On return, @c ownedResult[i] (i < GetNumOwnedVertices())
    contains the combination of all contributions from other ranks for owned vertex i, or 0 if there were none.
    The owned entries of @c ghostContrib are ignored.
  */
  void GatherFromGhosts(const ArrayRCP<const LO>& ghostContrib, Xpetra::CombineMode mode, ArrayRCP<LO>& ownedResult) const;

  //! Refresh the ghost entries of the vertex-to-aggregate map and of the processor-winner vector from their owners.
  void UpdateAggregateGhosts(Aggregates& aggregates) const;

  //@}

  //! @name Queries
  //@{

  //! Return true if owned vertex @c lid is a ghost vertex on rank @c rank (i.e., rank @c rank has it in its overlapping map).
  bool IsGhostedOn(LO lid, int rank) const;

  //! Rank owning vertex @c lid of the overlapping map.
  int GetOwnerRank(LO lid) const { return ownerRank_[lid]; }

  LO GetNumOwnedVertices() const { return numOwned_; }

  LO GetNumOverlapVertices() const { return numOverlap_; }

  const RCP<const Teuchos::Comm<int>> GetComm() const { return comm_; }

  //@}

 private:
  RCP<const Teuchos::Comm<int>> comm_;
  RCP<const Map> uniqueMap_;
  RCP<const Map> overlapMap_;
  RCP<const Import> importer_;

  LO numOwned_;
  LO numOverlap_;

  //! Owning rank of every vertex of the overlapping map.
  ArrayRCP<LO> ownerRank_;

  //! CSR lists of ranks which ghost a given owned vertex (built from the export lists of the importer).
  Array<LO> ghostedOnPtr_;
  Array<int> ghostedOnRanks_;
};

}  // namespace MueLu

#define MUELU_MISAGGREGATIONCOMMHELPER_SHORT

#endif /* MUELU_MISAGGREGATIONCOMMHELPER_DECL_HPP_ */
